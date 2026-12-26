"""Test-time Adaptive Early Exit halting rules and stats (`v4`).

Purely inference-time (no retraining required): runs directly on top of `v1`/`v2`
checkpoints during KV-cached decoding (`batch_size = 1`, `query_len = 1`) or
whole-sequence prefill halting.

Halting rules:
- `"rel_delta"`: `||h_t - h_{t-1}|| / (||h_{t-1}|| + eps) < threshold`
                 Cheap (one vector norm over `hidden_size`); gives real wall-clock speedups.
- `"entropy"`:   Shannon entropy of `lm_head(norm(h_t[:, -1:]))` < `threshold`
- `"max_prob"`:  Max softmax probability of `lm_head(norm(h_t[:, -1:]))` >= `threshold`
                 Note: on `Qwen3-0.6B`, `lm_head` is ~155M params (~26% of the model),
                 so entropy/max_prob checks can cost more than a 4-layer core block.

Important KV-cache nuance (documented explicitly for `exact` cache mode):
    When token `i` halts at `t* < T_max`, its `Prelude` KV, `shared_core` KV for
    `t = 1..t*`, and `Coda` KV (computed from `h_{t*}`) are all **exact**.
    However, skipped `shared_core` slots `t*+1..T_max` were never executed; carrying
    over `(K_{t*}, V_{t*})` (projected from `h_{t*-1}`) is an **approximation** of
    what `t*+1..T_max` would have projected from `h_{t*}`. With `rel_delta < tau`,
    `h_{t*} ~= h_{t*-1}`, keeping the approximation tight—and in `share_first` mode,
    slots `t >= 2` already reuse `(K_1, V_1)` so no carry-over copy is needed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

HaltRule = Literal["rel_delta", "entropy", "max_prob"]


@dataclass
class EarlyExitConfig:
    """Configuration for test-time adaptive early exit."""

    rule: HaltRule = "rel_delta"
    threshold: float = 0.05
    min_loops: int = 1
    max_loops: int = 4
    halt_during_prefill: bool = False  # False: run fixed `max_loops` on prompt prefill

    def __post_init__(self) -> None:
        if self.rule not in ("rel_delta", "entropy", "max_prob"):
            raise ValueError(f"Unsupported halt rule {self.rule!r}.")
        if self.min_loops < 1 or self.max_loops < self.min_loops:
            raise ValueError(
                f"Require 1 <= min_loops ({self.min_loops}) <= max_loops ({self.max_loops})."
            )


def compute_halt_metric(
    rule: HaltRule,
    h_prev: torch.Tensor,
    h_curr: torch.Tensor,
    norm: nn.Module | None = None,
    lm_head: nn.Module | None = None,
) -> float:
    """Compute the scalar halting metric for the last token (in `float32`)."""
    if rule == "rel_delta":
        # Measure on last token position (shape (B, 1, D) in decode; last pos in prefill).
        prev_last = h_prev[:, -1, :].float()
        curr_last = h_curr[:, -1, :].float()
        delta = (curr_last - prev_last).norm(dim=-1)
        denom = prev_last.norm(dim=-1) + 1e-8
        return float((delta / denom).mean().item())

    if norm is None or lm_head is None:
        raise ValueError(f"Halt rule {rule!r} requires `norm` and `lm_head`.")

    last_h = h_curr[:, -1:, :]
    logits = lm_head(norm(last_h))[:, -1, :].float()
    probs = F.softmax(logits, dim=-1)

    if rule == "entropy":
        log_probs = F.log_softmax(logits, dim=-1)
        return float((-(probs * log_probs).sum(dim=-1)).mean().item())

    # rule == "max_prob"
    return float(probs.max(dim=-1).values.mean().item())


def should_halt(rule: HaltRule, metric_value: float, threshold: float) -> bool:
    """Return True if the halting criterion is satisfied."""
    if rule == "max_prob":
        return metric_value >= threshold
    # Both "rel_delta" and "entropy" halt when *below* threshold.
    return metric_value < threshold


@dataclass
class ExitStats:
    """Accumulates exit-step counts across generated tokens."""

    counts: Counter[int] = field(default_factory=Counter)
    metric_sums: dict[int, float] = field(default_factory=dict)
    metric_counts: Counter[int] = field(default_factory=Counter)

    def record(self, exit_step: int, metric_value: float | None = None) -> None:
        self.counts[exit_step] += 1
        if metric_value is not None:
            self.metric_sums[exit_step] = self.metric_sums.get(exit_step, 0.0) + metric_value
            self.metric_counts[exit_step] += 1

    @property
    def total_tokens(self) -> int:
        return sum(self.counts.values())

    @property
    def avg_loops(self) -> float:
        total = self.total_tokens
        if total == 0:
            return 0.0
        return sum(step * cnt for step, cnt in self.counts.items()) / total

    def summary(self) -> dict[str, object]:
        total = max(self.total_tokens, 1)
        return {
            "total_tokens": self.total_tokens,
            "avg_loops": round(self.avg_loops, 4),
            "exit_counts": {str(k): v for k, v in sorted(self.counts.items())},
            "exit_fractions": {
                str(k): round(v / total, 4) for k, v in sorted(self.counts.items())
            },
            "mean_metric_by_exit": {
                str(k): round(self.metric_sums[k] / self.metric_counts[k], 4)
                for k in sorted(self.metric_counts)
            },
        }
