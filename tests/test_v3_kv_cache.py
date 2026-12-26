"""Offline unit tests for v3 LoopKVCache (exactness, stabilizers, LoRA, share_first)."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from looped_llm.bench.metrics import benchmark_generation
from looped_llm.modeling import (
    LoopKVCache,
    LoopedCausalLM,
    LoopedConfig,
    StabilizerConfig,
)
from looped_llm.training.lora import inject_lora_into_core


def _tiny_qwen3(num_layers: int = 6) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def _tiny_llama(num_layers: int = 4) -> LlamaForCausalLM:
    torch.manual_seed(1)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


@pytest.mark.parametrize("use_stabilizers", [False, True])
@pytest.mark.parametrize("num_loops", [1, 2, 3, 4])
@torch.inference_mode()
def test_exact_kv_cache_matches_uncached_qwen3(use_stabilizers: bool, num_loops: int) -> None:
    base = _tiny_qwen3(num_layers=6)
    stab_cfg = StabilizerConfig(max_loops=4) if use_stabilizers else None
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=num_loops),
        copy_weights=True,
        stabilizer_config=stab_cfg,
    )
    looped.eval()

    prompt = torch.randint(2, 64, (2, 5))
    new_tokens = torch.randint(2, 64, (2, 4))
    full_seq = torch.cat([prompt, new_tokens], dim=1)

    ref_logits = looped(full_seq, num_loops=num_loops, use_cache=False).logits

    # Prefill
    out = looped(prompt, num_loops=num_loops, use_cache=True, cache_mode="exact")
    cache = out.past_key_values
    assert isinstance(cache, LoopKVCache)
    assert cache.num_slots == 2 + num_loops * 2 + 2
    assert cache.get_seq_length() == 5
    assert torch.allclose(out.logits, ref_logits[:, :5, :], atol=1e-5, rtol=1e-5)

    # Token-by-token decode
    for i in range(new_tokens.shape[1]):
        step_tok = new_tokens[:, i : i + 1]
        out = looped(step_tok, num_loops=num_loops, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        assert cache is not None and cache.get_seq_length() == 5 + i + 1
        assert torch.allclose(out.logits, ref_logits[:, 5 + i : 6 + i, :], atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_exact_kv_cache_matches_uncached_llama() -> None:
    base = _tiny_llama(num_layers=4)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=1, core_layers=2, coda_layers=1, num_loops=3),
        copy_weights=True,
    )
    looped.eval()

    prompt = torch.randint(2, 64, (1, 6))
    nxt = torch.randint(2, 64, (1, 3))
    ref_logits = looped(torch.cat([prompt, nxt], dim=1), num_loops=3, use_cache=False).logits

    out = looped(prompt, num_loops=3, use_cache=True)
    cache = out.past_key_values
    assert cache is not None and cache.num_slots == 1 + 3 * 2 + 1
    assert torch.allclose(out.logits, ref_logits[:, :6, :], atol=1e-5, rtol=1e-5)

    for i in range(3):
        out = looped(nxt[:, i : i + 1], num_loops=3, use_cache=True, past_key_values=cache)
        assert torch.allclose(out.logits, ref_logits[:, 6 + i : 7 + i, :], atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_exact_kv_cache_with_lora_and_generate_match() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=3),
        copy_weights=True,
        stabilizer_config=StabilizerConfig(max_loops=4),
    )
    params = inject_lora_into_core(looped.shared_core, rank=4, alpha=8.0)
    # Give LoRA B nonzero values so the LoRA branch actively contributes
    for p in params:
        p.normal_(mean=0.0, std=0.05)
    looped.eval()

    prompt = torch.randint(2, 64, (2, 5))
    gen_uncached = looped.generate(prompt, max_new_tokens=6, do_sample=False, use_cache=False, eos_token_id=999)
    gen_cached = looped.generate(prompt, max_new_tokens=6, do_sample=False, use_cache=True, cache_mode="exact", eos_token_id=999)
    assert torch.equal(gen_uncached, gen_cached)

    # Also test right-padded batch decode parity
    padded = torch.tensor([[3, 4, 5, 0, 0], [6, 7, 8, 9, 10]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    gen_pad_uncached = looped.generate(padded, attention_mask=mask, max_new_tokens=3, use_cache=False, eos_token_id=999)
    gen_pad_cached = looped.generate(padded, attention_mask=mask, max_new_tokens=3, use_cache=True, eos_token_id=999)
    assert torch.equal(gen_pad_uncached, gen_pad_cached)


@torch.inference_mode()
def test_share_first_memory_savings_and_t1_exactness() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=4),
        copy_weights=True,
    )
    looped.eval()

    prompt = torch.randint(2, 64, (1, 8))
    nxt = torch.randint(2, 64, (1, 3))

    out_exact = looped(prompt, num_loops=4, use_cache=True, cache_mode="exact")
    out_share = looped(prompt, num_loops=4, use_cache=True, cache_mode="share_first")
    assert out_exact.past_key_values is not None and out_share.past_key_values is not None

    # Exact: 2 + 4*2 + 2 = 12 slots; share_first: 2 + 2 + 2 = 6 slots (exact 2x overall, 4x core savings)
    assert out_exact.past_key_values.num_slots == 12
    assert out_share.past_key_values.num_slots == 6
    assert out_share.past_key_values.memory_bytes() * 2 == out_exact.past_key_values.memory_bytes()

    # Decode steps must NOT duplicate sequence length inside shared core slots
    cache = out_share.past_key_values
    for i in range(3):
        looped(nxt[:, i : i + 1], num_loops=4, use_cache=True, past_key_values=cache)
        assert cache.get_seq_length() == 8 + i + 1

    # At T=1, share_first is mathematically identical to exact / uncached
    ref_t1 = looped(prompt, num_loops=1, use_cache=False).logits
    share_t1 = looped(prompt, num_loops=1, use_cache=True, cache_mode="share_first").logits
    assert torch.allclose(ref_t1, share_t1, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_benchmark_generation_cached_on_looped_model() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=2),
        copy_weights=True,
    )
    looped.eval()
    bench_exact = benchmark_generation(
        model=looped,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        prompt_len=8,
        gen_len=4,
        warmup_runs=1,
        timed_runs=1,
        use_cache=True,
        cache_mode="exact",
    )
    assert bench_exact["prefill_tok_per_sec"] > 0
    assert bench_exact["decode_tok_per_sec"] > 0
    assert bench_exact["kv_cache_slots"] == 8  # 2 + 2*2 + 2

    bench_share = benchmark_generation(
        model=looped,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        prompt_len=8,
        gen_len=4,
        warmup_runs=1,
        timed_runs=1,
        use_cache=True,
        cache_mode="share_first",
    )
    assert bench_share["kv_cache_slots"] == 6  # 2 + 2 + 2
    assert bench_share["kv_cache_mb"] < bench_exact["kv_cache_mb"]
