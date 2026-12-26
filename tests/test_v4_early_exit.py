"""Offline unit tests for v4 Adaptive Early Exit and KV carry-over."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from looped_llm.modeling import (
    EarlyExitConfig,
    ExitStats,
    LoopKVCache,
    LoopedCausalLM,
    LoopedConfig,
    StabilizerConfig,
)
from looped_llm.modeling.early_exit import compute_halt_metric, should_halt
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


def _build_looped(
    use_stabilizers: bool = True,
    with_lora: bool = False,
    num_loops: int = 4,
) -> LoopedCausalLM:
    base = _tiny_qwen3(num_layers=6)
    stab_cfg = StabilizerConfig(max_loops=num_loops) if use_stabilizers else None
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=num_loops),
        copy_weights=True,
        stabilizer_config=stab_cfg,
    )
    if with_lora:
        params = inject_lora_into_core(looped.shared_core, rank=4, alpha=8.0)
        torch.manual_seed(7)
        for p in params:
            p.normal_(mean=0.0, std=0.05)
    looped.eval()
    return looped


def test_early_exit_config_and_helpers() -> None:
    with pytest.raises(ValueError):
        EarlyExitConfig(rule="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EarlyExitConfig(min_loops=0, max_loops=4)
    with pytest.raises(ValueError):
        EarlyExitConfig(min_loops=3, max_loops=2)

    assert should_halt("rel_delta", 0.04, 0.05) is True
    assert should_halt("rel_delta", 0.05, 0.05) is False
    assert should_halt("entropy", 1.2, 1.5) is True
    assert should_halt("entropy", 1.5, 1.5) is False
    assert should_halt("max_prob", 0.9, 0.9) is True
    assert should_halt("max_prob", 0.89, 0.9) is False

    h_prev = torch.tensor([[[1.0, 0.0, 0.0]]])
    h_curr = torch.tensor([[[1.0, 0.1, 0.0]]])
    rel_d = compute_halt_metric("rel_delta", h_prev, h_curr)
    assert rel_d == pytest.approx(0.1, abs=1e-6)

    with pytest.raises(ValueError):
        compute_halt_metric("entropy", h_prev, h_curr)

    stats = ExitStats()
    stats.record(1, 0.02)
    stats.record(3, 0.04)
    stats.record(3, 0.02)
    summary = stats.summary()
    assert summary["total_tokens"] == 3
    assert summary["avg_loops"] == pytest.approx((1 + 3 + 3) / 3, abs=1e-4)
    assert summary["exit_counts"] == {"1": 1, "3": 2}
    assert summary["exit_fractions"] == {"1": 0.3333, "3": 0.6667}
    assert summary["mean_metric_by_exit"] == {"1": 0.02, "3": 0.03}


@pytest.mark.parametrize("cache_mode", ["exact", "share_first"])
@pytest.mark.parametrize("use_stabilizers", [False, True])
@torch.inference_mode()
def test_never_halt_matches_fixed_max_loops(cache_mode: str, use_stabilizers: bool) -> None:
    looped = _build_looped(use_stabilizers=use_stabilizers, num_loops=4)
    prompt = torch.randint(2, 64, (1, 6))
    new_tokens = torch.randint(2, 64, (1, 4))

    # Reference fixed T=4
    ref_out = looped(prompt, num_loops=4, use_cache=True, cache_mode=cache_mode)  # type: ignore[arg-type]
    ref_cache = ref_out.past_key_values
    ref_step_logits = []
    for i in range(new_tokens.shape[1]):
        step_out = looped(new_tokens[:, i : i + 1], num_loops=4, use_cache=True, past_key_values=ref_cache)
        ref_step_logits.append(step_out.logits)

    # Adaptive with threshold=0.0 (never halts)
    cfg = EarlyExitConfig(rule="rel_delta", threshold=0.0, min_loops=1, max_loops=4)
    stats = ExitStats()
    out = looped(
        prompt,
        use_cache=True,
        cache_mode=cache_mode,  # type: ignore[arg-type]
        early_exit=cfg,
        exit_stats=stats,
    )
    assert torch.allclose(out.logits, ref_out.logits, atol=1e-5, rtol=1e-5)
    assert out.num_loops == 4
    assert stats.total_tokens == 0  # prefill is not counted when halt_during_prefill=False

    cache = out.past_key_values
    for i in range(new_tokens.shape[1]):
        step_out = looped(
            new_tokens[:, i : i + 1],
            use_cache=True,
            past_key_values=cache,
            early_exit=cfg,
            exit_stats=stats,
        )
        assert step_out.num_loops == 4
        assert torch.allclose(step_out.logits, ref_step_logits[i], atol=1e-5, rtol=1e-5)

    assert stats.total_tokens == 4
    assert stats.avg_loops == pytest.approx(4.0)
    assert stats.counts == {4: 4}


@pytest.mark.parametrize("cache_mode", ["exact", "share_first"])
@pytest.mark.parametrize(
    ("rule", "threshold"),
    [
        ("rel_delta", 1e9),
        ("entropy", 1e9),
        ("max_prob", 0.0),
    ],
)
@torch.inference_mode()
def test_always_halt_matches_fixed_min_loops(cache_mode: str, rule: str, threshold: float) -> None:
    looped = _build_looped(use_stabilizers=True, num_loops=4)
    prompt = torch.randint(2, 64, (1, 5))
    new_tokens = torch.randint(2, 64, (1, 3))

    # Reference: prefill at T=4 (matching halt_during_prefill=False, so Coda KV comes from h_4),
    # then decode at fixed T=2 (reading core slots 0..1 and the shared T=4 Coda KV).
    ref_out = looped(prompt, num_loops=4, use_cache=True, cache_mode=cache_mode)  # type: ignore[arg-type]
    ref_cache = ref_out.past_key_values
    ref_step_logits = []
    for i in range(new_tokens.shape[1]):
        step_out = looped(new_tokens[:, i : i + 1], num_loops=2, use_cache=True, past_key_values=ref_cache)
        ref_step_logits.append(step_out.logits)

    # Adaptive always halts at min_loops=2
    cfg = EarlyExitConfig(rule=rule, threshold=threshold, min_loops=2, max_loops=4)  # type: ignore[arg-type]
    stats = ExitStats()
    out = looped(
        prompt,
        use_cache=True,
        cache_mode=cache_mode,  # type: ignore[arg-type]
        early_exit=cfg,
        exit_stats=stats,
    )
    assert out.num_loops == 4  # prefill still ran max_loops
    assert torch.allclose(out.logits, ref_out.logits, atol=1e-5, rtol=1e-5)

    cache = out.past_key_values
    assert isinstance(cache, LoopKVCache)
    for i in range(new_tokens.shape[1]):
        step_out = looped(
            new_tokens[:, i : i + 1],
            use_cache=True,
            past_key_values=cache,
            early_exit=cfg,
            exit_stats=stats,
        )
        assert step_out.num_loops == 2
        assert torch.allclose(step_out.logits, ref_step_logits[i], atol=1e-5, rtol=1e-5)
        for slot in cache._slots.values():
            assert slot.get_seq_length() == 5 + i + 1

    assert stats.total_tokens == 3
    assert stats.avg_loops == pytest.approx(2.0)
    assert stats.counts == {2: 3}


@pytest.mark.parametrize("cache_mode", ["exact", "share_first"])
@torch.inference_mode()
def test_mixed_halting_keeps_all_kv_slots_aligned(cache_mode: str) -> None:
    looped = _build_looped(use_stabilizers=True, num_loops=4)
    prompt = torch.randint(2, 64, (1, 6))
    new_tokens = torch.randint(2, 64, (1, 5))
    forced_exits = [1, 4, 2, 3, 1]

    init_cfg = EarlyExitConfig(rule="rel_delta", threshold=0.0, min_loops=1, max_loops=4)
    out = looped(prompt, use_cache=True, cache_mode=cache_mode, early_exit=init_cfg)  # type: ignore[arg-type]
    cache = out.past_key_values
    assert isinstance(cache, LoopKVCache)
    expected_slots = 2 + 4 * 2 + 2 if cache_mode == "exact" else 2 + 2 + 2
    assert cache.num_slots == expected_slots

    stats = ExitStats()
    for i, target_exit in enumerate(forced_exits):
        # min_loops=target_exit with threshold=1e9 forces exit cleanly at target_exit.
        step_cfg = EarlyExitConfig(rule="rel_delta", threshold=1e9, min_loops=target_exit, max_loops=4)
        step_out = looped(
            new_tokens[:, i : i + 1],
            use_cache=True,
            past_key_values=cache,
            early_exit=step_cfg,
            exit_stats=stats,
        )
        assert step_out.num_loops == target_exit
        assert cache.num_slots == expected_slots
        expected_len = 6 + i + 1
        for key, slot in cache._slots.items():
            assert slot.get_seq_length() == expected_len, f"Mismatch on slot {key}"

        # In exact mode, verify skipped slots received an exact copy of from_step's trailing token KV.
        if cache_mode == "exact" and target_exit < 4:
            from_step = target_exit - 1
            for layer_idx in range(2):
                src = cache._slots[("core", layer_idx, from_step)]
                assert src.key_cache is not None and src.value_cache is not None
                for dst_step in range(target_exit, 4):
                    dst = cache._slots[("core", layer_idx, dst_step)]
                    assert dst.key_cache is not None and dst.value_cache is not None
                    assert torch.equal(dst.key_cache[:, :, -1:, :], src.key_cache[:, :, -1:, :])
                    assert torch.equal(dst.value_cache[:, :, -1:, :], src.value_cache[:, :, -1:, :])

    assert stats.counts == {1: 2, 2: 1, 3: 1, 4: 1}
    assert stats.avg_loops == pytest.approx(sum(forced_exits) / len(forced_exits))


@torch.inference_mode()
def test_halt_during_prefill_carry_over() -> None:
    looped = _build_looped(use_stabilizers=True, num_loops=4)
    prompt = torch.randint(2, 64, (1, 7))
    nxt = torch.randint(2, 64, (1, 2))

    cfg = EarlyExitConfig(
        rule="rel_delta",
        threshold=1e9,
        min_loops=2,
        max_loops=4,
        halt_during_prefill=True,
    )
    stats = ExitStats()
    out = looped(prompt, use_cache=True, cache_mode="exact", early_exit=cfg, exit_stats=stats)
    ref_out = looped(prompt, num_loops=2, use_cache=True, cache_mode="exact")
    assert out.num_loops == 2
    assert torch.allclose(out.logits, ref_out.logits, atol=1e-5, rtol=1e-5)

    cache = out.past_key_values
    assert isinstance(cache, LoopKVCache)
    assert cache.num_slots == 2 + 4 * 2 + 2
    for slot in cache._slots.values():
        assert slot.get_seq_length() == 7

    for i in range(2):
        step_out = looped(
            nxt[:, i : i + 1],
            use_cache=True,
            past_key_values=cache,
            early_exit=cfg,
            exit_stats=stats,
        )
        ref_step = looped(nxt[:, i : i + 1], num_loops=2, use_cache=True, past_key_values=ref_out.past_key_values)
        assert step_out.num_loops == 2
        assert torch.allclose(step_out.logits, ref_step.logits, atol=1e-5, rtol=1e-5)

    assert stats.total_tokens == 3  # 1 prefill + 2 decode tokens
    assert stats.counts == {2: 3}


@torch.inference_mode()
def test_generate_early_exit_with_lora_and_batch_guard() -> None:
    looped = _build_looped(use_stabilizers=True, with_lora=True, num_loops=4)
    prompt = torch.randint(2, 64, (1, 5))

    ref_t4 = looped.generate(prompt, max_new_tokens=5, num_loops=4, use_cache=True, eos_token_id=999)
    ref_t2 = looped.generate(prompt, max_new_tokens=5, num_loops=2, use_cache=True, eos_token_id=999)

    stats_max = ExitStats()
    gen_max = looped.generate(
        prompt,
        max_new_tokens=5,
        use_cache=True,
        early_exit=EarlyExitConfig(rule="rel_delta", threshold=0.0, min_loops=1, max_loops=4),
        exit_stats=stats_max,
        eos_token_id=999,
    )
    assert torch.equal(gen_max, ref_t4)
    # 5 generated tokens = 1 prefill call (not counted when halt_during_prefill=False) + 4 decode calls.
    assert stats_max.counts == {4: 4}

    stats_min = ExitStats()
    gen_min = looped.generate(
        prompt,
        max_new_tokens=5,
        use_cache=True,
        early_exit=EarlyExitConfig(
            rule="rel_delta",
            threshold=1e9,
            min_loops=2,
            max_loops=4,
            halt_during_prefill=True,
        ),
        exit_stats=stats_min,
        eos_token_id=999,
    )
    assert torch.equal(gen_min, ref_t2)
    # 5 generated tokens = 1 prefill call (counted when halt_during_prefill=True) + 4 decode calls.
    assert stats_min.counts == {2: 5}

    # Conflicting num_loops raises ValueError
    with pytest.raises(ValueError):
        looped(
            prompt,
            num_loops=3,
            early_exit=EarlyExitConfig(max_loops=4),
        )

    # batch_size > 1 raises ValueError clearly rather than mixing halted/active items
    batched = torch.randint(2, 64, (2, 5))
    with pytest.raises(ValueError):
        looped.generate(
            batched,
            max_new_tokens=2,
            use_cache=True,
            early_exit=EarlyExitConfig(max_loops=4),
            eos_token_id=999,
        )
