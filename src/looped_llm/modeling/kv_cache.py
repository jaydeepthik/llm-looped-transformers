"""Loop-indexed KV cache for Looped Transformers (`v3`).

Why standard HF `DynamicCache` is not enough:
    In a standard decoder, each layer `l` executes once per token -> 1 `(K, V)` pair.
    In a looped decoder, each `shared_core` layer executes `T` times on *different*
    hidden states (`h_0 .. h_{T-1}`) -> `T` distinct `(K, V)` pairs per token.

This cache keys every `(K, V)` buffer by `(section, layer_idx, loop_step)` and supports:
- `"exact"`: stores independent `(K, V)` per loop iteration (`p + T*m + c` slots).
             Mathematically identical to uncached `v1`/`v2` forward().
- `"share_first"`: stores `shared_core` `(K, V)` only on loop `t=1` (`loop_step=0`)
                   and exposes a read-only view for `t=2..T` (`p + m + c` slots),
                   cutting core KV memory by `T`x as a lossy compression experiment.
"""

from __future__ import annotations

from typing import Literal

import torch

CacheMode = Literal["exact", "share_first"]


class _KVSlot:
    """Single-slot KV buffer matching Hugging Face attention's `.update(...)` protocol."""

    def __init__(self) -> None:
        self.key_cache: torch.Tensor | None = None
        self.value_cache: torch.Tensor | None = None

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        if self.key_cache is None:
            return 0
        return int(self.key_cache.shape[-2])

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, object] | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new `(K, V)` along sequence dim (`-2`) and return full `(K, V)`."""
        if self.key_cache is None or self.value_cache is None:
            self.key_cache = key_states
            self.value_cache = value_states
        else:
            self.key_cache = torch.cat([self.key_cache, key_states], dim=-2)
            self.value_cache = torch.cat([self.value_cache, value_states], dim=-2)
        return self.key_cache, self.value_cache

    def memory_bytes(self) -> int:
        total = 0
        if self.key_cache is not None:
            total += self.key_cache.numel() * self.key_cache.element_size()
        if self.value_cache is not None:
            total += self.value_cache.numel() * self.value_cache.element_size()
        return total


class _ReadOnlyKVSlotView:
    """Read-only proxy over loop 1's `_KVSlot` used by `share_first` on loops `t >= 2`."""

    def __init__(self, target: _KVSlot) -> None:
        self._target = target

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self._target.get_seq_length(layer_idx)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, object] | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._target.key_cache is None or self._target.value_cache is None:
            raise RuntimeError(
                "share_first read-only slot accessed before loop_step=0 populated the cache."
            )
        # Ignore new (K, V) from loop t >= 2 and attend to loop 1's cached memory bank.
        return self._target.key_cache, self._target.value_cache


class LoopKVCache:
    """KV cache indexed by `(section, layer_idx, loop_step)` for `LoopedCausalLM`."""

    def __init__(self, mode: CacheMode = "exact") -> None:
        if mode not in ("exact", "share_first"):
            raise ValueError(f"Unsupported cache mode {mode!r}. Expected 'exact' or 'share_first'.")
        self.mode: CacheMode = mode
        self._slots: dict[tuple[str, int, int], _KVSlot] = {}

    def get_slot(
        self,
        section: str,
        layer_idx: int,
        loop_step: int = 0,
    ) -> _KVSlot | _ReadOnlyKVSlotView:
        """Return the cache proxy for `(section, layer_idx, loop_step)`."""
        if self.mode == "share_first" and section == "core" and loop_step > 0:
            base_key = (section, layer_idx, 0)
            if base_key not in self._slots:
                raise RuntimeError(
                    f"Cannot share core KV for loop_step={loop_step} before loop_step=0 exists."
                )
            return _ReadOnlyKVSlotView(self._slots[base_key])

        key = (section, layer_idx, loop_step)
        if key not in self._slots:
            self._slots[key] = _KVSlot()
        return self._slots[key]

    def get_seq_length(self) -> int:
        """Return cached sequence length (from the first populated slot, or 0)."""
        for slot in self._slots.values():
            seq_len = slot.get_seq_length()
            if seq_len > 0:
                return seq_len
        return 0

    @property
    def num_slots(self) -> int:
        """Number of distinct `(K, V)` buffers allocated (`p + T*m + c` vs `p + m + c`)."""
        return len(self._slots)

    def memory_bytes(self) -> int:
        return sum(slot.memory_bytes() for slot in self._slots.values())

    def memory_mb(self) -> float:
        return round(self.memory_bytes() / (1024.0 * 1024.0), 4)

    def clear(self) -> None:
        self._slots.clear()

    def carry_over_core(
        self,
        from_step: int,
        to_steps: range | list[int],
        num_tokens: int = 1,
    ) -> None:
        """Copy trailing `num_tokens` core `(K, V)` from `from_step` into skipped `to_steps`.

        Used by `v4` test-time Adaptive Early Exit when halting at `t* = from_step + 1 < T_max`:
        - In `"share_first"` mode, loops `t >= 2` already reuse a read-only view over
          `loop_step=0`, so no carry-over copy is needed (no-op).
        - In `"exact"` mode, skipped `shared_core` slots `t*+1..T_max` were never executed;
          copying `(K_{t*}, V_{t*})` (projected from `h_{t*-1}`) is an **approximation** of
          what those later loops would have projected from `h_{t*}`. With `rel_delta < tau`,
          `h_{t*} ~= h_{t*-1}`, keeping the drift bounded while keeping every cache slot
          at identical `seq_len`.
        """
        if self.mode == "share_first" or num_tokens <= 0:
            return
        targets = list(to_steps)
        if not targets:
            return

        # Collect source layer indices first so creating new slots never mutates while iterating.
        core_layer_idxs = sorted(
            layer_idx
            for (section, layer_idx, step) in self._slots
            if section == "core" and step == from_step
        )
        if not core_layer_idxs:
            raise RuntimeError(
                f"Cannot carry over core KV from loop_step={from_step}: no core slots populated."
            )

        for layer_idx in core_layer_idxs:
            src_slot = self._slots[("core", layer_idx, from_step)]
            if src_slot.key_cache is None or src_slot.value_cache is None:
                raise RuntimeError(
                    f"Source core KV slot ('core', {layer_idx}, {from_step}) is empty."
                )
            k_slice = src_slot.key_cache[:, :, -num_tokens:, :]
            v_slice = src_slot.value_cache[:, :, -num_tokens:, :]
            for dst_step in targets:
                dst_slot = self.get_slot("core", layer_idx, dst_step)
                dst_slot.update(k_slice, v_slice, layer_idx)
