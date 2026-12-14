"""Prefill/decode latency, throughput, and memory benchmarking."""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch
from transformers import PreTrainedModel

from looped_llm.device import empty_cache, get_memory_stats_mb, reset_peak_memory, sync_device


@torch.inference_mode()
def benchmark_generation(
    model: PreTrainedModel,
    device: torch.device,
    prompt_len: int = 128,
    gen_len: int = 64,
    warmup_runs: int = 1,
    timed_runs: int = 3,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Benchmark prefill and autoregressive decode throughput separately."""
    vocab_size = int(getattr(model.config, "vocab_size", 1000))
    safe_token = min(10, vocab_size - 1)
    prompt_ids = torch.full((1, prompt_len), safe_token, dtype=torch.long, device=device)

    def _run_once() -> tuple[float, float]:
        sync_device(device)
        t0 = time.perf_counter()
        out = model(input_ids=prompt_ids, use_cache=use_cache)
        sync_device(device)
        prefill_s = time.perf_counter() - t0

        next_token = out.logits[:, -1:, :].argmax(dim=-1)
        past = out.past_key_values if use_cache else None
        full_seq = prompt_ids if not use_cache else None

        sync_device(device)
        t1 = time.perf_counter()
        for _ in range(gen_len):
            if use_cache:
                step_out = model(input_ids=next_token, past_key_values=past, use_cache=True)
                past = step_out.past_key_values
                next_token = step_out.logits[:, -1:, :].argmax(dim=-1)
            else:
                assert full_seq is not None
                full_seq = torch.cat([full_seq, next_token], dim=1)
                step_out = model(input_ids=full_seq, use_cache=False)
                next_token = step_out.logits[:, -1:, :].argmax(dim=-1)
        sync_device(device)
        decode_s = time.perf_counter() - t1
        return prefill_s, decode_s

    for _ in range(max(warmup_runs, 0)):
        _run_once()

    empty_cache(device)
    reset_peak_memory(device)

    prefill_times: list[float] = []
    decode_times: list[float] = []
    for _ in range(max(timed_runs, 1)):
        p_s, d_s = _run_once()
        prefill_times.append(p_s)
        decode_times.append(d_s)

    mean_prefill_s = statistics.mean(prefill_times)
    mean_decode_s = statistics.mean(decode_times)
    mem_stats = get_memory_stats_mb(device)

    return {
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "use_cache": use_cache,
        "timed_runs": timed_runs,
        "prefill_ms": round(mean_prefill_s * 1000.0, 2),
        "prefill_tok_per_sec": round(prompt_len / max(mean_prefill_s, 1e-9), 2),
        "decode_ms": round(mean_decode_s * 1000.0, 2),
        "decode_tok_per_sec": round(gen_len / max(mean_decode_s, 1e-9), 2),
        "memory": mem_stats,
    }
