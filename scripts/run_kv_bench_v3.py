"""CLI entrypoint for v3 KV-cache benchmarking & accuracy evaluation.

Compares:
- `uncached`: `use_cache=False` (v1/v2 reference oracle)
- `exact`: loop-indexed `LoopKVCache(mode="exact")` (`p + T*m + c` slots)
- `share_first`: `LoopKVCache(mode="share_first")` (`p + m + c` slots, T x less core KV memory)

Can load either a compact `v2` checkpoint (`.pt`) or a fresh `v1` base model split.
"""

from __future__ import annotations

import argparse
import json
import os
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

from looped_llm.bench.metrics import benchmark_generation
from looped_llm.config import BenchConfig, EvalConfig, ModelConfig
from looped_llm.device import get_device_info, resolve_device, resolve_dtype
from looped_llm.eval.perplexity import evaluate_wikitext2
from looped_llm.eval.reasoning import evaluate_gsm8k
from looped_llm.eval.synthetic import evaluate_synthetic_suite
from looped_llm.loader import load_model_and_tokenizer
from looped_llm.modeling import (
    CacheMode,
    LoopedCausalLM,
    LoopedConfig,
    load_looped_from_checkpoint,
)
from looped_llm.traces import TraceLogger, build_run_output_dir


class _CacheModeAdapter:
    """Thin wrapper forcing evaluators to run through `use_cache=True, cache_mode=...`."""

    def __init__(self, model: LoopedCausalLM, cache_mode: CacheMode) -> None:
        self._model = model
        self._cache_mode = cache_mode
        self.config = model.config

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # Allocate a fresh cache per independent forward call (e.g. each WikiText chunk).
        kwargs.setdefault("use_cache", True)
        kwargs.setdefault("cache_mode", self._cache_mode)
        return self._model(*args, **kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("use_cache", True)
        kwargs.setdefault("cache_mode", self._cache_mode)
        return self._model.generate(*args, **kwargs)


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v3 loop KV-cache speed, memory & accuracy benchmarks.")
    parser.add_argument("--config", type=str, default="configs/qwen3_0.6b_v3_mac.yaml")
    parser.add_argument("--run-name", type=str, default=None, help="Override run_name (avoids overwriting previous results).")
    parser.add_argument("--checkpoint", type=str, default=None, help="Override v2 .pt checkpoint path.")
    parser.add_argument("--modes", type=str, nargs="+", default=None, choices=["uncached", "exact", "share_first"])
    parser.add_argument("--loops", type=int, nargs="+", default=None, help="Override sweep_loops.")
    parser.add_argument("--no-traces", action="store_true", help="Disable JSONL trace logging.")
    return parser.parse_args()


def main() -> None:
    run_start = time.perf_counter()
    args = parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    run_name = args.run_name or raw.get("run_name", "qwen3_0.6b_v3")
    seed = int(raw.get("seed", 42))
    results_dir = raw.get("results_dir", "results")
    model_cfg = ModelConfig(**(raw.get("model") or {}))
    eval_cfg = EvalConfig(**(raw.get("eval") or {}))
    if args.no_traces:
        eval_cfg.save_traces = False
    bench_cfg = BenchConfig(**(raw.get("bench") or {}))

    v3_raw = raw.get("kv_bench") or {}
    checkpoint_path = args.checkpoint if args.checkpoint is not None else v3_raw.get("checkpoint")
    sweep_loops = list(args.loops or v3_raw.get("sweep_loops", [1, 2, 3, 4]))
    modes = list(args.modes or v3_raw.get("modes", ["uncached", "exact", "share_first"]))
    eval_modes = list(v3_raw.get("eval_modes", ["exact", "share_first"]))
    eval_uncached_bench = "uncached" in modes

    torch.manual_seed(seed)
    device = resolve_device(model_cfg.device)
    dtype = resolve_dtype(model_cfg.dtype, device)
    dev_info = get_device_info(device, dtype)

    print(f"[v3] Run: {run_name}")
    print(f"[v3] Device: {dev_info}")

    ckpt_meta: dict[str, Any] | None = None
    if checkpoint_path:
        print(f"[v3] Loading v2 checkpoint: {checkpoint_path}")
        looped, tokenizer, ckpt_meta = load_looped_from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            dtype=dtype,
            attn_implementation=model_cfg.attn_implementation,
            cache_dir=model_cfg.cache_dir,
            model_name_override=model_cfg.name,
        )
        print(f"[v3] Restored checkpoint: has_lora={ckpt_meta['has_lora']}, stabilizers={ckpt_meta['stabilizers_summary']}")
    else:
        print(f"[v3] No checkpoint given; loading fresh v1 split of {model_cfg.name}")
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

    run_dir = build_run_output_dir(results_dir, model_cfg.name, version="v3")
    out_path = run_dir / f"{run_name}.json"

    sweep_results: dict[str, Any] = {}
    t_durations: list[float] = []

    for step_idx, t in enumerate(sweep_loops, start=1):
        t_start = time.perf_counter()
        looped.loop_config.num_loops = t
        eff_depth = looped.loop_config.effective_depth(t)
        eta_str = (
            _fmt_duration((sum(t_durations) / len(t_durations)) * (len(sweep_loops) - step_idx + 1))
            if t_durations
            else "estimating..."
        )
        print(f"\n[v3] === T={t} ({step_idx}/{len(sweep_loops)}, eff_depth={eff_depth}) | eta={eta_str} ===")

        bench_by_mode: dict[str, Any] = {}
        if eval_uncached_bench:
            print("[v3]   bench: uncached ...")
            bench_by_mode["uncached"] = benchmark_generation(
                model=looped,  # type: ignore[arg-type]
                device=device,
                prompt_len=bench_cfg.prompt_len,
                gen_len=bench_cfg.gen_len,
                warmup_runs=bench_cfg.warmup_runs,
                timed_runs=bench_cfg.timed_runs,
                use_cache=False,
            )
            print(f"[v3]     decode={bench_by_mode['uncached']['decode_tok_per_sec']} tok/s")

        for mode in modes:
            if mode == "uncached":
                continue
            print(f"[v3]   bench: {mode} ...")
            bench_by_mode[mode] = benchmark_generation(
                model=looped,  # type: ignore[arg-type]
                device=device,
                prompt_len=bench_cfg.prompt_len,
                gen_len=bench_cfg.gen_len,
                warmup_runs=bench_cfg.warmup_runs,
                timed_runs=bench_cfg.timed_runs,
                use_cache=True,
                cache_mode=mode,
            )
            b = bench_by_mode[mode]
            print(
                f"[v3]     decode={b['decode_tok_per_sec']} tok/s | "
                f"slots={b.get('kv_cache_slots')} | kv_mb={b.get('kv_cache_mb')}"
            )

        eval_by_mode: dict[str, Any] = {}
        for mode in eval_modes:
            if mode not in modes:
                continue
            adapter = _CacheModeAdapter(looped, cache_mode=mode)  # type: ignore[arg-type]
            trace_path = (
                run_dir / "traces" / f"{run_name}_T{t}_{mode}.jsonl" if eval_cfg.save_traces else None
            )
            mode_eval: dict[str, Any] = {}
            with TraceLogger(trace_path, enabled=eval_cfg.save_traces) as tracer:
                if eval_cfg.run_synthetic:
                    mode_eval["synthetic"] = evaluate_synthetic_suite(
                        model=adapter,  # type: ignore[arg-type]
                        tokenizer=tokenizer,
                        device=device,
                        depths=eval_cfg.synthetic_depths,
                        samples_per_depth=eval_cfg.synthetic_samples_per_depth,
                        seed=seed,
                        tracer=tracer,
                    )
                if eval_cfg.run_wikitext:
                    mode_eval["wikitext2"] = evaluate_wikitext2(
                        model=adapter,  # type: ignore[arg-type]
                        tokenizer=tokenizer,
                        device=device,
                        max_samples=eval_cfg.wikitext_max_samples,
                        seq_len=eval_cfg.wikitext_seq_len,
                        cache_dir=eval_cfg.dataset_cache_dir,
                    )
                if eval_cfg.run_gsm8k:
                    st = time.perf_counter()
                    print(f"[v3]   eval ({mode}): gsm8k ({eval_cfg.gsm8k_max_samples} samples) ...")
                    mode_eval["gsm8k"] = evaluate_gsm8k(
                        model=adapter,  # type: ignore[arg-type]
                        tokenizer=tokenizer,
                        device=device,
                        max_samples=eval_cfg.gsm8k_max_samples,
                        max_new_tokens=eval_cfg.gsm8k_max_new_tokens,
                        cache_dir=eval_cfg.dataset_cache_dir,
                        tracer=tracer,
                    )
                    g = mode_eval["gsm8k"]
                    print(
                        f"[v3]     done in {_fmt_duration(time.perf_counter() - st)} -> "
                        f"acc={g['accuracy']:.3f} ({g['correct']}/{g['total']})"
                    )
            eval_by_mode[mode] = mode_eval

        elapsed = time.perf_counter() - t_start
        t_durations.append(elapsed)
        sweep_results[f"T_{t}"] = {
            "num_loops": t,
            "effective_depth": eff_depth,
            "elapsed_sec": round(elapsed, 2),
            "bench": bench_by_mode,
            "eval": eval_by_mode,
        }

    # Print compact comparison table
    print(f"\n[v3] === Summary ({run_name}) | total={_fmt_duration(time.perf_counter() - run_start)} ===")
    print(
        f"{'T':>3} | {'Mode':<11} | {'Dec tok/s':>9} | {'Slots':>5} | {'KV MB':>6} | "
        f"{'PPL':>6} | {'VarTrk':>6} | {'ModAdd':>6} | {'GSM8K':>6}"
    )
    print("-" * 82)
    for entry in sweep_results.values():
        t = entry["num_loops"]
        for mode in modes:
            b = entry["bench"].get(mode, {})
            ev = entry["eval"].get(mode, {})
            print(
                f"{t:>3} | {mode:<11} | {str(b.get('decode_tok_per_sec', '-')):>9} | "
                f"{str(b.get('kv_cache_slots', '-')):>5} | {str(b.get('kv_cache_mb', '-')):>6} | "
                f"{str(ev.get('wikitext2', {}).get('perplexity', '-')):>6} | "
                f"{str(ev.get('synthetic', {}).get('variable_tracking', {}).get('overall_accuracy', '-')):>6} | "
                f"{str(ev.get('synthetic', {}).get('modular_addition', {}).get('overall_accuracy', '-')):>6} | "
                f"{str(ev.get('gsm8k', {}).get('accuracy', '-')):>6}"
            )

    results = {
        "version": "v3",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "config": raw,
        "environment": dev_info,
        "checkpoint": ckpt_meta,
        "sweep": sweep_results,
    }
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[v3] Saved results -> {out_path}")


if __name__ == "__main__":
    main()
