"""Offline unit tests for v2 LoopStabilizers and LoopedCausalLM integration."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from looped_llm.modeling import (
    LoopedCausalLM,
    LoopedConfig,
    LoopStabilizers,
    StabilizerConfig,
)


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


def test_stabilizer_param_counts_and_safe_init() -> None:
    cfg = StabilizerConfig(max_loops=4, per_channel_gate=False)
    stab = LoopStabilizers(hidden_size=32, config=cfg)
    summary = stab.summary()

    # step_emb (4*32) + anchor_scale (4*1) + loop_gate (4*1)
    assert summary["num_params"] == 4 * 32 + 4 + 4
    assert abs(summary["gate_alphas"][0] - 0.982) < 1e-3  # type: ignore[index]
    assert all(abs(a - 0.1192) < 1e-3 for a in summary["gate_alphas"][1:])  # type: ignore[index]
    assert summary["anchor_scales"] == [0.0, 0.0, 0.0, 0.0]
    assert summary["step_emb_norms"] == [0.0, 0.0, 0.0, 0.0]

    # Per-channel gates/anchors
    cfg_vec = StabilizerConfig(max_loops=4, per_channel_gate=True)
    stab_vec = LoopStabilizers(hidden_size=32, config=cfg_vec)
    assert stab_vec.summary()["num_params"] == 3 * (4 * 32)


def test_stabilizer_clamps_step_index_beyond_max_loops() -> None:
    stab = LoopStabilizers(hidden_size=16, config=StabilizerConfig(max_loops=3))
    h_prev = torch.randn(1, 4, 16)
    h_0 = torch.randn(1, 4, 16)
    h_core = torch.randn(1, 4, 16)

    # step_idx=4 should clamp to last slot (index 2) without raising
    out_in = stab.prepare_input(h_prev, h_0, step_idx=4)
    out_gate = stab.apply_gate(h_prev, h_core, step_idx=4)
    assert torch.equal(out_in, stab.prepare_input(h_prev, h_0, step_idx=2))
    assert torch.equal(out_gate, stab.apply_gate(h_prev, h_core, step_idx=2))


@torch.inference_mode()
def test_stabilized_t1_matches_plain_when_gate_open() -> None:
    base = _tiny_qwen3(num_layers=6)
    loop_cfg = LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=1)

    plain = LoopedCausalLM.from_pretrained_model(base, loop_cfg, copy_weights=True)
    stab_open = LoopedCausalLM.from_pretrained_model(
        base,
        loop_cfg,
        copy_weights=True,
        stabilizer_config=StabilizerConfig(max_loops=4, gate_init_first=20.0),
    )
    plain.eval()
    stab_open.eval()

    x = torch.randint(2, 64, (2, 6))
    assert torch.allclose(plain(x).logits, stab_open(x).logits, atol=1e-5, rtol=1e-5)


def test_gradients_flow_through_all_stabilizers() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=3),
        copy_weights=True,
        stabilizer_config=StabilizerConfig(max_loops=4),
    )
    looped.train()
    assert looped.stabilizers is not None

    x = torch.randint(2, 64, (2, 8))
    logits = looped(x, num_loops=3).logits
    loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()

    for name in ["step_emb", "anchor_scale", "loop_gate"]:
        param = getattr(looped.stabilizers, name)
        assert param.grad is not None
        assert param.grad.abs().sum().item() > 0.0
