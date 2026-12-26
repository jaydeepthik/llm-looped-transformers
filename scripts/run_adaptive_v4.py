"""CLI entrypoint for v4 test-time Adaptive Early Exit sweeps.

Sweeps halting thresholds (`rel_delta`, `entropy`, or `max_prob`) on top of an
existing `v1`/`v2` checkpoint with zero retraining, measuring the real
accuracy-vs-compute Pareto curve (`avg_loops`, exit histogram, `tok/s`, KV MB)
on `GSM8K` and a controlled decode benchmark.

Exact vs. approximate KV carry-over note:
    When a decode token halts at `t* < T_max`, `Prelude`, `core` slots `1..t*`,
    and `Coda` KV are exact; in `exact` mode, skipped core slots `t*+1..T_max`
    carry over `(K_{t*}, V_{t*})` (projected from `h_{t*-1}`) as an approximation.
    In `share_first` mode, carry-over is a no-op because `t >= 2` already reuses
    loop `1`'s KV buffer.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keep all Hugging Face hub, tokenizer, and dataset downloads inside the working directory.
_LOCAL_HF_HOME = (Path.cwd() / ".hf_cache").resolve()
os.environ.setdefault("HF_HOME", str(_LOCAL_HF_HOME))
os.environ.setdefault("HF_DATASETS_CACHE", str(_LOCAL_HF_HOME / "datasets"))

import torch
import yaml

from looped_llm.config import BenchConfig, EvalConfig, ModelConfig
from looped_llm.device import (
    empty_cache,
    get_device_info,
    get_memory_stats_mb,
    reset_peak_memory,
    resolve_device,
    resolve_dtype,
    sync_device,
)
from looped_llm.eval.reasoning import evaluate_gsm8k
from looped_llm.loader import load_model_and_tokenizer
from looped_llm.modeling import (
    CacheMode,
    EarlyExitConfig,
    ExitStats,
    HaltRule,
    LoopedCausalLM,
    LoopedConfig,
    load_looped_from_checkpoint,
)
from looped_llm.traces import TraceLogger, build_run_output_dir


class _AdaptiveAdapter:
    """Thin wrapper routing `generate()` through `LoopKVCache` + `EarlyExitConfig`."""

    def __init__(
        self,
        model: LoopedCausalLM,
        device: torch.device,
        cache_mode: CacheMode,
        early_exit: EarlyExitConfig,
        exit_stats: ExitStats,
    ) -> None:
        self._model = model
        self._device = device
        self._cache_mode = cache_mode
        self._early_exit = early_exit
        self._exit_stats = exit_stats
        self.config = model.config
        self.generated_tokens = 0
        self.decode_wall_s = 0.0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("use_cache", True)
        kwargs.setdefault("cache_mode", self._cache_mode)
        kwargs.setdefault("early_exit", self._early_exit)
        kwargs.setdefault("exit_stats", self._exit_stats)
        return self._model(*args, **kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids") if "input_ids" in kwargs else args[0]
        prompt_len = int(input_ids.shape[1])
        kwargs.setdefault("use_cache", True)
        kwargs.setdefault("cache_mode", self._cache_mode)
        kwargs.setdefault("early_exit", self._early_exit)
        kwargs.setdefault("exit_stats", self._exit_stats)

        sync_device(self._device)
        t0 = time.perf_counter()
        out_ids = self._model.generate(*args, **kwargs)
        sync_device(self._device)
        self.decode_wall_s += time.perf_counter() - t0
        self.generated_tokens += int(out_ids.shape[1]) - prompt_len
        return out_ids


@torch.inference_mode()
def _benchmark_adaptive_decode(
    model: LoopedCausalLM,
    tokenizer: Any,
    device: torch.device,
    cache_mode: CacheMode,
    early_exit: EarlyExitConfig,
    prompt_len: int = 128,
    gen_len: int = 64,
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> dict[str, Any]:
    """Controlled prefill/decode benchmark with `EarlyExitConfig` and `ExitStats`."""
    # Use realistic text tokens (not a single repeated token) so halting metrics behave normally.
    seed_text = (
        "A farmer has 24 apples and buys 3 boxes with 12 apples each. "
        "He gives half of all apples to his neighbor and sells the rest for $2 each. "
        "Let us solve this step by step. First, total boxes contain 3 * 12 = 36 apples. "
    )
    ids = tokenizer(seed_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    if ids.numel() == 0:
        ids = torch.full((prompt_len,), 10, dtype=torch.long)
    repeats = (prompt_len + int(ids.numel()) - 1) // int(ids.numel())
    prompt_ids = ids.repeat(repeats)[:prompt_len].unsqueeze(0).to(device)

    def _run_once(stats: ExitStats | None) -> tuple[float, float, dict[str, Any]]:
        sync_device(device)
        t0 = time.perf_counter()
        out = model(
            input_ids=prompt_ids,
            use_cache=True,
            cache_mode=cache_mode,
            early_exit=early_exit,
            exit_stats=stats,
        )
        sync_device(device)
        prefill_s = time.perf_counter() - t0

        next_token = out.logits[:, -1:, :].argmax(dim=-1)
        past = out.past_key_values

        sync_device(device)
        t1 = time.perf_counter()
        for _ in range(gen_len):
            step_out = model(
                input_ids=next_token,
                past_key_values=past,
                use_cache=True,
                cache_mode=cache_mode,
                early_exit=early_exit,
                exit_stats=stats,
            )
            past = step_out.past_key_values
            next_token = step_out.logits[:, -1:, :].argmax(dim=-1)
        sync_device(device)
        decode_s = time.perf_counter() - t1

        kv_info: dict[str, Any] = {}
        if past is not None:
            kv_info["kv_cache_slots"] = past.num_slots
            kv_info["kv_cache_mb"] = past.memory_mb()
        return prefill_s, decode_s, kv_info

    for _ in range(max(warmup_runs, 0)):
        _run_once(stats=None)

    empty_cache(device)
    reset_peak_memory(device)

    prefill_times: list[float] = []
    decode_times: list[float] = []
    last_kv_info: dict[str, Any] = {}
    stats = ExitStats()
    for _ in range(max(timed_runs, 1)):
        p_s, d_s, kv_info = _run_once(stats=stats)
        prefill_times.append(p_s)
        decode_times.append(d_s)
        last_kv_info = kv_info

    mean_prefill_s = statistics.mean(prefill_times)
    mean_decode_s = statistics.mean(decode_times)
    return {
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "cache_mode": cache_mode,
        "timed_runs": timed_runs,
        "prefill_ms": round(mean_prefill_s * 1000.0, 2),
        "prefill_tok_per_sec": round(prompt_len / max(mean_prefill_s, 1e-9), 2),
        "decode_ms": round(mean_decode_s * 1000.0, 2),
        "decode_tok_per_sec": round(gen_len / max(mean_decode_s, 1e-9), 2),
        "memory": get_memory_stats_mb(device),
        "exit_stats": stats.summary(),
        **last_kv_info,
    }


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


def _fmt_thr_slug(threshold: float) -> str:
    return f"{threshold:g}".replace("-", "m").replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v4 test-time Adaptive Early Exit sweep.")
    parser.add_argument("--config", type=str, default="configs/qwen3_0.6b_v4_mac.yaml")
    parser.add_argument("--run-name", type=str, default=None, help="Override run_name.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Override v2 .pt checkpoint path.")
    parser.add_argument("--modes", type=str, nargs="+", default=None, choices=["exact", "share_first"])
    parser.add_argument("--rule", type=str, default=None, choices=["rel_delta", "entropy", "max_prob"])
    parser.add_argument("--thresholds", type=float, nargs="+", default=None)
    parser.add_argument("--min-loops", type=int, default=None)
    parser.add_argument("--max-loops", type=int, default=None)
    parser.add_argument("--halt-during-prefill", action="store_true", help="Allow prefill halting too.")
    parser.add_argument("--gsm8k-samples", type=int, default=None, help="Override gsm8k_max_samples.")
    parser.add_argument("--no-traces", action="store_true", help="Disable JSONL trace logging.")
    return parser.parse_args()


def main() -> None:
    run_start = time.perf_counter()
    args = parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    run_name = args.run_name or raw.get("run_name", "qwen3_0.6b_v4")
    seed = int(raw.get("seed", 42))
    results_dir = raw.get("results_dir", "results")
    model_cfg = ModelConfig(**(raw.get("model") or {}))
    eval_cfg = EvalConfig(**(raw.get("eval") or {}))
    if args.no_traces:
        eval_cfg.save_traces = False
    if args.gsm8k_samples is not None:
        eval_cfg.gsm8k_max_samples = args.gsm8k_samples
    bench_cfg = BenchConfig(**(raw.get("bench") or {}))

    v4_raw = raw.get("adaptive") or {}
    checkpoint_path = args.checkpoint if args.checkpoint is not None else v4_raw.get("checkpoint")
    modes: list[CacheMode] = list(args.modes or v4_raw.get("modes", ["exact"]))
    rule: HaltRule = args.rule or v4_raw.get("rule", "rel_delta")
    thresholds = [float(x) for x in (args.thresholds if args.thresholds is not None else v4_raw.get("thresholds", [0.0, 0.03, 0.05, 0.08, 0.15, 1.0]))]
    min_loops = int(args.min_loops if args.min_loops is not None else v4_raw.get("min_loops", 1))
    max_loops = int(args.max_loops if args.max_loops is not None else v4_raw.get("max_loops", 4))
    halt_during_prefill = bool(args.halt_during_prefill or v4_raw.get("halt_during_prefill", False))
    run_bench = bool(v4_raw.get("run_bench", True))

    torch.manual_seed(seed)
    device = resolve_device(model_cfg.device)
    dtype = resolve_dtype(model_cfg.dtype, device)
    dev_info = get_device_info(device, dtype)

    print(f"[v4] Run: {run_name}")
    print(f"[v4] Device: {dev_info}")
    print(
        f"[v4] Rule: {rule} | loops=[{min_loops}..{max_loops}] | "
        f"halt_during_prefill={halt_during_prefill} | modes={modes} | thresholds={thresholds}"
    )

    ckpt_meta: dict[str, Any] | None = None
    if checkpoint_path:
        print(f"[v4] Loading v2 checkpoint: {checkpoint_path}")
        looped, tokenizer, ckpt_meta = load_looped_from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            dtype=dtype,
            attn_implementation=model_cfg.attn_implementation,
            cache_dir=model_cfg.cache_dir,
            model_name_override=model_cfg.name,
        )
        print(
            f"[v4] Restored checkpoint: has_lora={ckpt_meta['has_lora']}, "
            f"stabilizers={ckpt_meta['stabilizers_summary']}"
        )
    else:
        print(f"[v4] No checkpoint given; loading fresh v1 split of {model_cfg.name}")
        base_model, tokenizer = load_model_and_tokenizer(
            model_name=model_cfg.name,
            device=device,
            dtype=dtype,
            attn_implementation=model_cfg.attn_implementation,
            cache_dir=model_cfg.cache_dir,
        )
        loop_raw = raw.get("loop") or {}
        looped = LoopedCausalLM.from_pretrained_model(
            base_model, LoopedConfig(**loop_raw), copy_weights=False
        )
        looped.eval()

    run_dir = build_run_output_dir(results_dir, model_cfg.name, version="v4")
    out_path = run_dir / f"{run_name}.json"

    sweep_entries: list[dict[str, Any]] = []
    total_jobs = len(modes) * len(thresholds)
    job_durations: list[float] = []
    job_idx = 0

    for mode in modes:
        for threshold in thresholds:
            job_idx += 1
            job_start = time.perf_counter()
            eta_str = (
                _fmt_duration((sum(job_durations) / len(job_durations)) * (total_jobs - job_idx + 1))
                if job_durations
                else "estimating..."
            )
            print(
                f"\n[v4] === ({job_idx}/{total_jobs}) mode={mode} | {rule} threshold={threshold:g} | "
                f"eta={eta_str} ==="
            )

            ee_cfg = EarlyExitConfig(
                rule=rule,
                threshold=threshold,
                min_loops=min_loops,
                max_loops=max_loops,
                halt_during_prefill=halt_during_prefill,
            )

            bench_res: dict[str, Any] | None = None
            if run_bench:
                print("[v4]   bench: adaptive decode ...")
                bench_res = _benchmark_adaptive_decode(
                    model=looped,
                    tokenizer=tokenizer,
                    device=device,
                    cache_mode=mode,
                    early_exit=ee_cfg,
                    prompt_len=bench_cfg.prompt_len,
                    gen_len=bench_cfg.gen_len,
                    warmup_runs=bench_cfg.warmup_runs,
                    timed_runs=bench_cfg.timed_runs,
                )
                print(
                    f"[v4]     decode={bench_res['decode_tok_per_sec']} tok/s | "
                    f"avg_loops={bench_res['exit_stats']['avg_loops']:.2f} | "
                    f"kv_mb={bench_res.get('kv_cache_mb')}"
                )

            eval_res: dict[str, Any] = {}
            if eval_cfg.run_gsm8k:
                st = time.perf_counter()
                stats = ExitStats()
                adapter = _AdaptiveAdapter(
                    model=looped,
                    device=device,
                    cache_mode=mode,
                    early_exit=ee_cfg,
                    exit_stats=stats,
                )
                trace_path = (
                    run_dir / "traces" / f"{run_name}_{mode}_{rule}_thr{_fmt_thr_slug(threshold)}.jsonl"
                    if eval_cfg.save_traces
                    else None
                )
                print(f"[v4]   eval: gsm8k ({eval_cfg.gsm8k_max_samples} samples) ...")
                with TraceLogger(trace_path, enabled=eval_cfg.save_traces) as tracer:
                    gsm_res = evaluate_gsm8k(
                        model=adapter,  # type: ignore[arg-type]
                        tokenizer=tokenizer,
                        device=device,
                        max_samples=eval_cfg.gsm8k_max_samples,
                        max_new_tokens=eval_cfg.gsm8k_max_new_tokens,
                        cache_dir=eval_cfg.dataset_cache_dir,
                        tracer=tracer,
                    )
                gsm_res["exit_stats"] = stats.summary()
                gsm_res["total_generated_tokens"] = adapter.generated_tokens
                gsm_res["gen_wall_sec"] = round(adapter.decode_wall_s, 2)
                gsm_res["gen_tok_per_sec"] = round(
                    adapter.generated_tokens / max(adapter.decode_wall_s, 1e-9), 2
                )
                eval_res["gsm8k"] = gsm_res
                print(
                    f"[v4]     done in {_fmt_duration(time.perf_counter() - st)} -> "
                    f"acc={gsm_res['accuracy']:.3f} ({gsm_res['correct']}/{gsm_res['total']}) | "
                    f"avg_loops={gsm_res['exit_stats']['avg_loops']:.2f} | "
                    f"{gsm_res['gen_tok_per_sec']} tok/s"
                )

            elapsed = time.perf_counter() - job_start
            job_durations.append(elapsed)
            sweep_entries.append(
                {
                    "cache_mode": mode,
                    "rule": rule,
                    "threshold": threshold,
                    "min_loops": min_loops,
                    "max_loops": max_loops,
                    "halt_during_prefill": halt_during_prefill,
                    "elapsed_sec": round(elapsed, 2),
                    "bench": bench_res,
                    "eval": eval_res,
                }
            )

    # Print compact Pareto summary table
    print(f"\n[v4] === Summary ({run_name}) | total={_fmt_duration(time.perf_counter() - run_start)} ===")
    print(
        f"{'Mode':<11} | {'Thr':>6} | {'AvgL(b)':>7} | {'Bench tok/s':>11} | "
        f"{'AvgL(g)':>7} | {'GSM tok/s':>9} | {'GSM8K':>6} | {'Exit Fractions'}"
    )
    print("-" * 102)
    for entry in sweep_entries:
        b = entry.get("bench") or {}
        g = (entry.get("eval") or {}).get("gsm8k") or {}
        b_es = b.get("exit_stats") or {}
        g_es = g.get("exit_stats") or {}
        fracs = g_es.get("exit_fractions") or b_es.get("exit_fractions") or {}
        print(
            f"{entry['cache_mode']:<11} | {entry['threshold']:>6g} | "
            f"{str(b_es.get('avg_loops', '-')):>7} | "
            f"{str(b.get('decode_tok_per_sec', '-')):>11} | "
            f"{str(g_es.get('avg_loops', '-')):>7} | "
            f"{str(g.get('gen_tok_per_sec', '-')):>9} | "
            f"{str(g.get('accuracy', '-')):>6} | {fracs}"
        )

    results = {
        "version": "v4",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "config": raw,
        "environment": dev_info,
        "checkpoint": ckpt_meta,
        "sweep": sweep_entries,
    }
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[v4] Saved results -> {out_path}")


if __name__ == "__main__":
    main()
