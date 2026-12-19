"""CLI entrypoint for v0 baseline evaluation and systems benchmarking."""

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

from looped_llm.bench.metrics import benchmark_generation
from looped_llm.config import RunConfig, load_config
from looped_llm.device import get_device_info, resolve_device, resolve_dtype
from looped_llm.eval.perplexity import evaluate_wikitext2
from looped_llm.eval.reasoning import evaluate_arc_challenge, evaluate_gsm8k
from looped_llm.eval.synthetic import evaluate_synthetic_suite
from looped_llm.loader import inspect_model_architecture, load_model_and_tokenizer
from looped_llm.traces import TraceLogger, build_run_output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v0 baseline model evaluation & benchmarks.")
    parser.add_argument("--config", type=str, default="configs/smollm2_135m_mac.yaml")
    parser.add_argument("--model", type=str, default=None, help="Override model name.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto/mps/cuda/cpu).")
    parser.add_argument("--dtype", type=str, default=None, help="Override dtype (auto/fp16/bf16/fp32).")
    parser.add_argument("--cache-dir", type=str, default=None, help="Local directory to store HF models.")
    parser.add_argument("--results-dir", type=str, default=None, help="Base directory for per-model results.")
    parser.add_argument("--no-traces", action="store_true", help="Disable per-example JSONL trace logging.")
    parser.add_argument("--skip-hf-datasets", action="store_true", help="Run only synthetic + speed benchmarks.")
    parser.add_argument("--output-json", type=str, default=None, help="Explicit output JSON path.")
    return parser.parse_args()


def apply_overrides(cfg: RunConfig, args: argparse.Namespace) -> RunConfig:
    if args.model:
        cfg.model.name = args.model
    if args.device:
        cfg.model.device = args.device
    if args.dtype:
        cfg.model.dtype = args.dtype
    if args.cache_dir is not None:
        cfg.model.cache_dir = args.cache_dir
    if args.results_dir is not None:
        cfg.results_dir = args.results_dir
    if args.no_traces:
        cfg.eval.save_traces = False
    if args.skip_hf_datasets:
        cfg.eval.run_wikitext = False
        cfg.eval.run_arc = False
        cfg.eval.run_gsm8k = False
    return cfg


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


def main() -> None:
    run_start = time.perf_counter()
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)

    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.model.device)
    dtype = resolve_dtype(cfg.model.dtype, device)
    dev_info = get_device_info(device, dtype)

    print(f"[v0] Run: {cfg.run_name}")
    print(f"[v0] Device: {dev_info}")
    print(f"[v0] Loading model: {cfg.model.name}")

    model, tokenizer = load_model_and_tokenizer(
        model_name=cfg.model.name,
        device=device,
        dtype=dtype,
        attn_implementation=cfg.model.attn_implementation,
        trust_remote_code=cfg.model.trust_remote_code,
        cache_dir=cfg.model.cache_dir,
    )
    arch = inspect_model_architecture(model)
    print(f"[v0] Architecture: {arch}")

    run_dir = build_run_output_dir(cfg.results_dir, cfg.model.name, version="v0")
    out_path = Path(args.output_json) if args.output_json else run_dir / f"{cfg.run_name}.json"
    trace_path = (out_path.parent / "traces" / f"{out_path.stem}.jsonl") if cfg.eval.save_traces else None

    results: dict[str, Any] = {
        "version": "v0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": cfg.run_name,
        "trace_file": str(trace_path) if trace_path is not None else None,
        "config": cfg.to_dict(),
        "environment": dev_info,
        "architecture": arch,
        "eval": {},
        "bench": {},
    }

    with TraceLogger(trace_path, enabled=cfg.eval.save_traces) as tracer:
        if cfg.eval.run_synthetic:
            t0 = time.perf_counter()
            print(
                f"[v0] Synthetic suite ({len(cfg.eval.synthetic_depths)} depths x "
                f"{cfg.eval.synthetic_samples_per_depth} samples)..."
            )
            results["eval"]["synthetic"] = evaluate_synthetic_suite(
                model=model,
                tokenizer=tokenizer,
                device=device,
                depths=cfg.eval.synthetic_depths,
                samples_per_depth=cfg.eval.synthetic_samples_per_depth,
                seed=cfg.seed,
                tracer=tracer,
            )
            vt = results["eval"]["synthetic"]["variable_tracking"]["overall_accuracy"]
            ma = results["eval"]["synthetic"]["modular_addition"]["overall_accuracy"]
            print(f"[v0]   done in {_fmt_duration(time.perf_counter() - t0)} -> var_track={vt:.3f}, mod_add={ma:.3f}")

        if cfg.eval.run_wikitext:
            t0 = time.perf_counter()
            print(
                f"[v0] WikiText-2 perplexity (max_samples={cfg.eval.wikitext_max_samples}, "
                f"seq_len={cfg.eval.wikitext_seq_len})..."
            )
            results["eval"]["wikitext2"] = evaluate_wikitext2(
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_samples=cfg.eval.wikitext_max_samples,
                seq_len=cfg.eval.wikitext_seq_len,
                cache_dir=cfg.eval.dataset_cache_dir,
            )
            wt = results["eval"]["wikitext2"]
            print(
                f"[v0]   done in {_fmt_duration(time.perf_counter() - t0)} -> "
                f"ppl={wt['perplexity']} (nll={wt['nll']}, chunks={wt['num_chunks']})"
            )

        if cfg.eval.run_arc:
            t0 = time.perf_counter()
            print(f"[v0] ARC-Challenge ({cfg.eval.arc_max_samples} samples)...")
            results["eval"]["arc_challenge"] = evaluate_arc_challenge(
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_samples=cfg.eval.arc_max_samples,
                cache_dir=cfg.eval.dataset_cache_dir,
                tracer=tracer,
            )
            arc = results["eval"]["arc_challenge"]
            print(
                f"[v0]   done in {_fmt_duration(time.perf_counter() - t0)} -> "
                f"acc={arc['accuracy']:.3f} ({arc['correct']}/{arc['total']})"
            )

        if cfg.eval.run_gsm8k:
            t0 = time.perf_counter()
            print(
                f"[v0] GSM8K ({cfg.eval.gsm8k_max_samples} samples, "
                f"max_new_tokens={cfg.eval.gsm8k_max_new_tokens})..."
            )
            results["eval"]["gsm8k"] = evaluate_gsm8k(
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_samples=cfg.eval.gsm8k_max_samples,
                max_new_tokens=cfg.eval.gsm8k_max_new_tokens,
                cache_dir=cfg.eval.dataset_cache_dir,
                tracer=tracer,
            )
            gsm = results["eval"]["gsm8k"]
            print(
                f"[v0]   done in {_fmt_duration(time.perf_counter() - t0)} -> "
                f"acc={gsm['accuracy']:.3f} ({gsm['correct']}/{gsm['total']})"
            )

        results["trace_count"] = tracer.count

    t0 = time.perf_counter()
    print(
        f"[v0] Benchmark (prompt={cfg.bench.prompt_len}, gen={cfg.bench.gen_len}, "
        f"runs={cfg.bench.timed_runs}, use_cache=True)..."
    )
    results["bench"]["generation_cached"] = benchmark_generation(
        model=model,
        device=device,
        prompt_len=cfg.bench.prompt_len,
        gen_len=cfg.bench.gen_len,
        warmup_runs=cfg.bench.warmup_runs,
        timed_runs=cfg.bench.timed_runs,
        use_cache=True,
    )
    b = results["bench"]["generation_cached"]
    print(
        f"[v0]   done in {_fmt_duration(time.perf_counter() - t0)} -> "
        f"prefill={b['prefill_tok_per_sec']} tok/s | decode={b['decode_tok_per_sec']} tok/s | mem={b['memory']}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    total_elapsed = time.perf_counter() - run_start
    print(f"\n[v0] Finished in {_fmt_duration(total_elapsed)} | Saved results -> {out_path}")
    if trace_path is not None:
        print(f"[v0] Saved traces ({results['trace_count']} rows) -> {trace_path}")


if __name__ == "__main__":
    main()
