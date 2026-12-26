"""Lightweight, identity-initialized stabilizers for looped transformers (`v2`).

All three mechanisms are designed so that at initialization (training step 0),
a `12 + 4 + 12` `middle_slice` model stays close to the unmodified `v0` baseline:
- Loop Gate (`g_t`): blends core output with the *previous* loop state `h_{t-1}`.
  Initialized near 1.0 for loop 1 (`+4.0`) and gently closed for loops >= 2 (`-2.0`).
- Step Embedding (`e_t`): zero-initialized per-iteration vector added before the core
  so the weight-tied layers know which loop step `t` they are executing.
- Input Injection / Anchor (`beta_t`): zero-initialized additive term (`h_{t-1} + beta_t * h_0`)
  that pulls the loop state's **direction** back toward the original prelude output `h_0`
  (under `RMSNorm`). Note: without `loop_gate`, additive injection increases raw L2 norm
  across loops even while reducing angular/perplexity drift; use a convex blend if you
  want norm-preserving anchoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class StabilizerConfig:
    """Toggleable configuration for `v2` loop stabilizers."""

    max_loops: int = 4
    use_loop_gate: bool = True
    use_step_emb: bool = True
    use_input_injection: bool = True
    per_channel_gate: bool = False  # False: scalar per loop; True: vector (hidden_size,) per loop
    gate_init_first: float = 4.0    # sigmoid(4.0) ~= 0.982 (pass loop 1 almost unchanged)
    gate_init_rest: float = -2.0    # sigmoid(-2.0) ~= 0.119 (gentle nudge on extra loops)


class LoopStabilizers(nn.Module):
    """Holds learnable per-loop stabilizers for `t = 1 .. max_loops`."""

    def __init__(self, hidden_size: int, config: StabilizerConfig) -> None:
        super().__init__()
        if config.max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {config.max_loops}.")
        self.hidden_size = hidden_size
        self.config = config

        # 1. Step / Iteration Embeddings: (max_loops, hidden_size), zero-initialized
        if config.use_step_emb:
            self.step_emb = nn.Parameter(torch.zeros(config.max_loops, hidden_size))
        else:
            self.register_parameter("step_emb", None)

        # 2. Input Injection (anchor residual from h_0): zero-initialized
        if config.use_input_injection:
            anchor_dim = hidden_size if config.per_channel_gate else 1
            self.anchor_scale = nn.Parameter(torch.zeros(config.max_loops, anchor_dim))
        else:
            self.register_parameter("anchor_scale", None)

        # 3. Loop Stabilization Gate (blends Core(h) with h_{t-1})
        if config.use_loop_gate:
            gate_dim = hidden_size if config.per_channel_gate else 1
            init_vals = torch.full((config.max_loops, gate_dim), config.gate_init_rest)
            init_vals[0] = config.gate_init_first
            self.loop_gate = nn.Parameter(init_vals)
        else:
            self.register_parameter("loop_gate", None)

    def _step_index(self, step_idx: int) -> int:
        """Clamp 0-based loop index to `max_loops - 1` so higher test-time T still runs."""
        if step_idx < 0:
            raise ValueError(f"step_idx must be >= 0, got {step_idx}.")
        return min(step_idx, self.config.max_loops - 1)

    def prepare_input(
        self,
        h_prev: torch.Tensor,
        h_prelude: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        """Apply step embedding and input injection *before* running `shared_core`."""
        idx = self._step_index(step_idx)
        h_in = h_prev
        if self.step_emb is not None:
            h_in = h_in + self.step_emb[idx].to(dtype=h_in.dtype)
        if self.anchor_scale is not None:
            scale = self.anchor_scale[idx].to(dtype=h_in.dtype)
            h_in = h_in + scale * h_prelude
        return h_in

    def apply_gate(
        self,
        h_prev: torch.Tensor,
        h_core: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        """Blend `h_core` with `h_prev` *after* running `shared_core`."""
        if self.loop_gate is None:
            return h_core
        idx = self._step_index(step_idx)
        alpha = torch.sigmoid(self.loop_gate[idx]).to(dtype=h_core.dtype)
        return alpha * h_core + (1.0 - alpha) * h_prev

    def summary(self) -> dict[str, list[float] | int]:
        """Return JSON-friendly snapshot of learned gate values and anchor scales."""
        info: dict[str, list[float] | int] = {
            "num_params": sum(p.numel() for p in self.parameters()),
        }
        if self.loop_gate is not None:
            alphas = torch.sigmoid(self.loop_gate.detach().float()).mean(dim=-1)
            info["gate_alphas"] = [round(float(v), 4) for v in alphas.tolist()]
        if self.anchor_scale is not None:
            scales = self.anchor_scale.detach().float().mean(dim=-1)
            info["anchor_scales"] = [round(float(v), 4) for v in scales.tolist()]
        if self.step_emb is not None:
            norms = self.step_emb.detach().float().norm(dim=-1)
            info["step_emb_norms"] = [round(float(v), 4) for v in norms.tolist()]
        return info
