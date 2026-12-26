"""Offline unit tests for v1 LoopedCausalLM (correctness, init modes, generation)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from looped_llm.bench.diagnostics import analyze_loop_states
from looped_llm.config import load_config
from looped_llm.eval.perplexity import evaluate_token_chunks_perplexity
from looped_llm.eval.scoring import score_choices
from looped_llm.modeling import LoopedCausalLM, LoopedConfig


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [2 + (ord(ch) % 60) for ch in text]
        return ([1] + ids) if add_special_tokens else ids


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


@torch.inference_mode()
def test_t1_exact_partition_matches_hf_qwen3_unpadded_and_padded() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=1, core_init="middle_slice"),
        copy_weights=True,
    )
    looped.eval()

    # 1. Unpadded batch
    input_ids = torch.randint(2, 64, (2, 7))
    hf_logits = base(input_ids=input_ids, use_cache=False).logits
    loop_logits = looped(input_ids=input_ids).logits
    assert torch.allclose(hf_logits, loop_logits, atol=1e-5, rtol=1e-5)

    # 2. Right-padded batch (matches score_choices padding layout)
    padded_ids = torch.tensor([[3, 4, 5, 6, 0, 0], [7, 8, 9, 10, 11, 12]])
    attn_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
    hf_pad_logits = base(input_ids=padded_ids, attention_mask=attn_mask, use_cache=False).logits
    loop_pad_logits = looped(input_ids=padded_ids, attention_mask=attn_mask).logits

    valid = attn_mask.bool()
    assert torch.allclose(hf_pad_logits[valid], loop_pad_logits[valid], atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_t1_exact_partition_matches_hf_llama() -> None:
    base = _tiny_llama(num_layers=4)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=1, core_layers=2, coda_layers=1, num_loops=1, core_init="middle_slice"),
        copy_weights=True,
    )
    looped.eval()

    input_ids = torch.randint(2, 64, (2, 6))
    hf_logits = base(input_ids=input_ids, use_cache=False).logits
    loop_logits = looped(input_ids=input_ids).logits
    assert torch.allclose(hf_logits, loop_logits, atol=1e-5, rtol=1e-5)


def test_compressed_middle_slice_and_average_buckets() -> None:
    base = _tiny_qwen3(num_layers=6)

    # Middle pool is layers [1, 2, 3, 4]; middle_slice(2) picks [2, 3]
    sliced = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=1, core_layers=2, coda_layers=1, num_loops=3, core_init="middle_slice"),
    )
    assert len(sliced.prelude) == 1
    assert len(sliced.shared_core) == 2
    assert len(sliced.coda) == 1
    assert sliced.loop_config.effective_depth() == 1 + 3 * 2 + 1
    assert torch.equal(
        sliced.shared_core[0].self_attn.q_proj.weight,
        base.model.layers[2].self_attn.q_proj.weight,
    )

    # average_buckets(2) averages [1, 2] -> core[0] and [3, 4] -> core[1]
    averaged = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=1, core_layers=2, coda_layers=1, num_loops=2, core_init="average_buckets"),
    )
    expected_w0 = 0.5 * (
        base.model.layers[1].self_attn.q_proj.weight + base.model.layers[2].self_attn.q_proj.weight
    )
    assert torch.allclose(averaged.shared_core[0].self_attn.q_proj.weight, expected_w0, atol=1e-6)


def test_invalid_loop_configs_raise() -> None:
    base = _tiny_qwen3(num_layers=4)
    with pytest.raises(ValueError):
        LoopedCausalLM.from_pretrained_model(
            base, LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=1)
        )
    with pytest.raises(ValueError):
        LoopedCausalLM.from_pretrained_model(
            base, LoopedConfig(prelude_layers=1, core_layers=2, coda_layers=1, num_loops=0)
        )


@torch.inference_mode()
def test_multi_loop_states_and_uncached_generate() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=1, core_layers=2, coda_layers=1, num_loops=1),
    )
    looped.eval()

    x = torch.randint(2, 64, (1, 5))
    out_t1 = looped(x, num_loops=1, return_loop_states=True)
    out_t3 = looped(x, num_loops=3, return_loop_states=True)

    assert out_t1.num_loops == 1
    assert out_t3.num_loops == 3
    assert out_t1.loop_states is not None and len(out_t1.loop_states) == 2  # post-prelude + 1 loop
    assert out_t3.loop_states is not None and len(out_t3.loop_states) == 4  # post-prelude + 3 loops
    assert not torch.allclose(out_t1.logits, out_t3.logits)

    gen = looped.generate(x, max_new_tokens=4, do_sample=False, num_loops=2, eos_token_id=999)
    assert gen.shape == (1, 9)

    # Verify generated tokens match manual step-by-step greedy forward
    manual = x.clone()
    for _ in range(4):
        nxt = looped(manual, num_loops=2).logits[:, -1:, :].argmax(dim=-1)
        manual = torch.cat([manual, nxt], dim=1)
    assert torch.equal(gen, manual)


@torch.inference_mode()
def test_looped_model_works_with_v0_evaluators() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=1, core_layers=2, coda_layers=1, num_loops=2),
    )
    looped.eval()
    device = torch.device("cpu")
    tok = _CharTokenizer()

    best_idx, scores = score_choices(
        model=looped,  # type: ignore[arg-type]
        tokenizer=tok,  # type: ignore[arg-type]
        prompt="Answer: ",
        choices=["0", "1", "2"],
        device=device,
    )
    assert 0 <= best_idx < 3
    assert len(scores) == 3

    ppl = evaluate_token_chunks_perplexity(
        model=looped,  # type: ignore[arg-type]
        chunks=[torch.randint(2, 60, (12,))],
        device=device,
    )
    assert ppl["perplexity"] > 1.0

    # Matches benchmark_generation calling convention (both uncached and v3 cached)
    out_nocache = looped(input_ids=torch.randint(2, 60, (1, 6)), use_cache=False)
    assert out_nocache.logits.shape == (1, 6, 64)
    out_cached = looped(input_ids=torch.randint(2, 60, (1, 6)), use_cache=True)
    assert out_cached.past_key_values is not None


@torch.inference_mode()
def test_loop_diagnostics_and_v1_yaml_configs() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=1, core_layers=2, coda_layers=1, num_loops=3),
    )
    looped.eval()
    x = torch.randint(2, 64, (1, 5))
    out = looped(x, num_loops=3, return_loop_states=True)
    assert out.loop_states is not None

    stats = analyze_loop_states(looped, out.loop_states, top_k=3)
    assert len(stats) == 4
    assert stats[0]["label"] == "prelude"
    assert "cosine_sim_prev" not in stats[0]
    for step_idx in range(1, 4):
        assert stats[step_idx]["label"] == f"loop_{step_idx}"
        assert -1.0 <= stats[step_idx]["cosine_sim_prev"] <= 1.0
        assert stats[step_idx]["rel_delta_prev"] >= 0.0
        assert len(stats[step_idx]["top_k"]) == 3

    root = Path(__file__).resolve().parents[1]
    for name in [
        "qwen3_0.6b_v1_exact_mac.yaml",
        "qwen3_0.6b_v1_compressed_mac.yaml",
        "qwen3_0.6b_v1_exact_colab.yaml",
        "qwen3_0.6b_v1_compressed_colab.yaml",
    ]:
        cfg = load_config(root / "configs" / name)
        assert cfg.loop is not None
        assert len(cfg.loop.sweep_loops) >= 1
