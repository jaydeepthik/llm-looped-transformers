"""CLI entrypoint for v1 zero-shot Looped Transformer evaluation & diagnostics."""

from __future__ import annotations

import argparse
import gc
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

from looped_llm.bench.diagnostics import run_loop_diagnostics_on_prompt
from looped_llm.bench.metrics import benchmark_generation
from looped_llm.config import LoopRunConfig, RunConfig, load_config
from looped_llm.device import empty_cache, get_device_info, resolve_device, resolve_dtype
from looped_llm.eval.perplexity import evaluate_wikitext2
from looped_llm.eval.reasoning import evaluate_arc_challenge, evaluate_gsm8k
from looped_llm.eval.synthetic import evaluate_synthetic_suite
from looped_llm.loader import inspect_model_architecture, load_model_and_tokenizer
from looped_llm.modeling import LoopedCausalLM, LoopedConfig
from looped_llm.traces import TraceLogger, build_run_output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v1 zero-shot looped transformer sweep.")
    parser.add_argument("--config", type=str, default="configs/qwen3_0.6b_v1_exact_mac.yaml")
    parser.add_argument("--model", type=str, default=None, help="Override base model name.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto/mps/cuda/cpu).")
    parser.add_argument("--dtype", type=str, default=None, help="Override dtype (auto/fp16/bf16/fp32).")
    parser.add_argument("--loops", type=int, nargs="+", default=None, help="Override sweep_loops (e.g. 1 2 3 4).")
    parser.add_argument("--core-init", type=str, default=None, choices=["middle_slice", "average_buckets"])
    parser.add_argument("--skip-hf-datasets", action="store_true", help="Skip WikiText-2, ARC, and GSM8K.")
    parser.add_argument("--no-traces", action="store_true", help="Disable JSONL trace logging.")
    return parser.parse_args()


def _apply_overrides(cfg: RunConfig, args: argparse.Namespace) -> LoopRunConfig:
    if cfg.loop is None:
        raise ValueError("Config is missing a `loop:` section required for v1.")
    if args.model:
        cfg.model.name = args.model
    if args.device:
        cfg.model.device = args.device
    if args.dtype:
        cfg.model.dtype = args.dtype
    if args.loops:
        cfg.loop.sweep_loops = args.loops
    if args.core_init:
        cfg.loop.core_init = args.core_init
    if args.no_traces:
        cfg.eval.save_traces = False
    if args.skip_hf_datasets:
        cfg.eval.run_wikitext = False
        cfg.eval.run_arc = False
        cfg.eval.run_gsm8k = False
    return cfg.loop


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
    cfg = load_config(args.config)
    loop_run = _apply_overrides(cfg, args)

    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.model.device)
    dtype = resolve_dtype(cfg.model.dtype, device)
    dev_info = get_device_info(device, dtype)

    print(f"[v1] Run: {cfg.run_name}")
    print(f"[v1] Device: {dev_info}")
    print(f"[v1] Loading base model: {cfg.model.name}")

    base_model, tokenizer = load_model_and_tokenizer(
        model_name=cfg.model.name,
        device=device,
        dtype=dtype,
        attn_implementation=cfg.model.attn_implementation,
        trust_remote_code=cfg.model.trust_remote_code,
        cache_dir=cfg.model.cache_dir,
    )
    base_arch = inspect_model_architecture(base_model)

    loop_cfg = LoopedConfig(
        prelude_layers=loop_run.prelude_layers,
        core_layers=loop_run.core_layers,
        coda_layers=loop_run.coda_layers,
        num_loops=loop_run.sweep_loops[0],
        core_init=loop_run.core_init,  # type: ignore[arg-type]
    )
    looped = LoopedCausalLM.from_pretrained_model(
        base_model,
        loop_cfg,
        copy_weights=False,
    )
    # Release reference to unused base model wrapper (and discarded middle layers).
    del base_model
    gc.collect()
    empty_cache(device)
    looped.eval()

    looped_params = sum(p.numel() for p in looped.parameters())
    looped_bytes = sum(p.numel() * p.element_size() for p in looped.parameters())
    print(
        f"[v1] Looped split: prelude={loop_cfg.prelude_layers}, core={loop_cfg.core_layers} "
        f"({loop_cfg.core_init}), coda={loop_cfg.coda_layers} | "
        f"params={looped_params / 1e6:.2f}M (was {base_arch['total_params_millions']}M)"
    )

    run_dir = build_run_output_dir(cfg.results_dir, cfg.model.name, version="v1")
    out_path = run_dir / f"{cfg.run_name}.json"

    max_loops = max(loop_run.sweep_loops)
    print(f"[v1] Running hidden-state & Logit Lens diagnostics up to T={max_loops}...")
    diagnostics = [
        run_loop_diagnostics_on_prompt(
            model=looped,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            num_loops=max_loops,
            top_k=loop_run.diagnostic_top_k,
        )
        for prompt in loop_run.diagnostic_prompts
    ]

    sweep_results: dict[str, Any] = {}
    sweep_start = time.perf_counter()
    t_durations: list[float] = []
    num_t = len(loop_run.sweep_loops)

    for step_idx, t in enumerate(loop_run.sweep_loops, start=1):
        t_iter_start = time.perf_counter()
        looped.loop_config.num_loops = t
        eff_depth = looped.loop_config.effective_depth(t)

        elapsed_total = time.perf_counter() - sweep_start
        remaining_steps = num_t - step_idx + 1
        eta_str = (
            _fmt_duration((sum(t_durations) / len(t_durations)) * remaining_steps)
            if t_durations
            else "estimating..."
        )
        print(
            f"\n[v1] === T={t} ({step_idx}/{num_t}, eff_depth={eff_depth}) | "
            f"elapsed={_fmt_duration(elapsed_total)} | eta={eta_str} ==="
        )

        trace_path = (
            run_dir / "traces" / f"{cfg.run_name}_T{t}.jsonl" if cfg.eval.save_traces else None
        )
        t_eval: dict[str, Any] = {}
        with TraceLogger(trace_path, enabled=cfg.eval.save_traces) as tracer:
            if cfg.eval.run_synthetic:
                st = time.perf_counter()
                print(
                    f"[v1]   synthetic ({len(cfg.eval.synthetic_depths)} depths x "
                    f"{cfg.eval.synthetic_samples_per_depth} samples)..."
                )
                t_eval["synthetic"] = evaluate_synthetic_suite(
                    model=looped,  # type: ignore[arg-type]
                    tokenizer=tokenizer,
                    device=device,
                    depths=cfg.eval.synthetic_depths,
                    samples_per_depth=cfg.eval.synthetic_samples_per_depth,
                    seed=cfg.seed,
                    tracer=tracer,
                )
                vt = t_eval["synthetic"]["variable_tracking"]["overall_accuracy"]
                ma = t_eval["synthetic"]["modular_addition"]["overall_accuracy"]
                print(f"[v1]     done in {_fmt_duration(time.perf_counter() - st)} -> var_track={vt:.3f}, mod_add={ma:.3f}")

            if cfg.eval.run_wikitext:
                st = time.perf_counter()
                print(
                    f"[v1]   wikitext2 (max_samples={cfg.eval.wikitext_max_samples}, "
                    f"seq_len={cfg.eval.wikitext_seq_len})..."
                )
                t_eval["wikitext2"] = evaluate_wikitext2(
                    model=looped,  # type: ignore[arg-type]
                    tokenizer=tokenizer,
                    device=device,
                    max_samples=cfg.eval.wikitext_max_samples,
                    seq_len=cfg.eval.wikitext_seq_len,
                    cache_dir=cfg.eval.dataset_cache_dir,
                )
                wt = t_eval["wikitext2"]
                print(
                    f"[v1]     done in {_fmt_duration(time.perf_counter() - st)} -> "
                    f"ppl={wt['perplexity']} (nll={wt['nll']}, chunks={wt['num_chunks']})"
                )

            if cfg.eval.run_arc:
                st = time.perf_counter()
                print(f"[v1]   arc_challenge ({cfg.eval.arc_max_samples} samples)...")
                t_eval["arc_challenge"] = evaluate_arc_challenge(
                    model=looped,  # type: ignore[arg-type]
                    tokenizer=tokenizer,
                    device=device,
                    max_samples=cfg.eval.arc_max_samples,
                    cache_dir=cfg.eval.dataset_cache_dir,
                    tracer=tracer,
                )
                arc = t_eval["arc_challenge"]
                print(
                    f"[v1]     done in {_fmt_duration(time.perf_counter() - st)} -> "
                    f"acc={arc['accuracy']:.3f} ({arc['correct']}/{arc['total']})"
                )

            if cfg.eval.run_gsm8k:
                st = time.perf_counter()
                print(
                    f"[v1]   gsm8k ({cfg.eval.gsm8k_max_samples} samples, "
                    f"max_new_tokens={cfg.eval.gsm8k_max_new_tokens})..."
                )
                t_eval["gsm8k"] = evaluate_gsm8k(
                    model=looped,  # type: ignore[arg-type]
                    tokenizer=tokenizer,
                    device=device,
                    max_samples=cfg.eval.gsm8k_max_samples,
                    max_new_tokens=cfg.eval.gsm8k_max_new_tokens,
                    cache_dir=cfg.eval.dataset_cache_dir,
                    tracer=tracer,
                )
                gsm = t_eval["gsm8k"]
                print(
                    f"[v1]     done in {_fmt_duration(time.perf_counter() - st)} -> "
                    f"acc={gsm['accuracy']:.3f} ({gsm['correct']}/{gsm['total']})"
                )
            trace_count = tracer.count

        t_bench: dict[str, Any] = {}
        if loop_run.run_bench:
            st = time.perf_counter()
            print(
                f"[v1]   bench (prompt={cfg.bench.prompt_len}, gen={cfg.bench.gen_len}, "
                f"runs={cfg.bench.timed_runs}, use_cache=False)..."
            )
            t_bench["generation_uncached"] = benchmark_generation(
                model=looped,  # type: ignore[arg-type]
                device=device,
                prompt_len=cfg.bench.prompt_len,
                gen_len=cfg.bench.gen_len,
                warmup_runs=cfg.bench.warmup_runs,
                timed_runs=cfg.bench.timed_runs,
                use_cache=False,
            )
            b = t_bench["generation_uncached"]
            print(
                f"[v1]     done in {_fmt_duration(time.perf_counter() - st)} -> "
                f"prefill={b['prefill_tok_per_sec']} tok/s | decode={b['decode_tok_per_sec']} tok/s"
            )

        iter_elapsed = time.perf_counter() - t_iter_start
        t_durations.append(iter_elapsed)
        rem_after = num_t - step_idx
        eta_after = _fmt_duration((sum(t_durations) / len(t_durations)) * rem_after) if rem_after > 0 else "0.0s"

        sweep_results[f"T_{t}"] = {
            "num_loops": t,
            "effective_depth": eff_depth,
            "elapsed_sec": round(iter_elapsed, 2),
            "trace_file": str(trace_path) if trace_path is not None else None,
            "trace_count": trace_count,
            "eval": t_eval,
            "bench": t_bench,
        }

        ppl = t_eval.get("wikitext2", {}).get("perplexity")
        arc_acc = t_eval.get("arc_challenge", {}).get("accuracy")
        vt = t_eval.get("synthetic", {}).get("variable_tracking", {}).get("overall_accuracy")
        ma = t_eval.get("synthetic", {}).get("modular_addition", {}).get("overall_accuracy")
        tps = t_bench.get("generation_uncached", {}).get("decode_tok_per_sec")
        print(
            f"[v1] T={t} done in {_fmt_duration(iter_elapsed)} (ETA left: {eta_after}) -> "
            f"ppl={ppl} | arc={arc_acc} | var_track={vt} | mod_add={ma} | dec={tps} tok/s | traces={trace_count}"
        )

    total_elapsed = time.perf_counter() - run_start
    print(f"\n[v1] === Summary ({cfg.run_name}) | total={_fmt_duration(total_elapsed)} ===")
    print(f"{'T':>3} | {'Depth':>5} | {'PPL':>7} | {'ARC-C':>6} | {'VarTrk':>6} | {'ModAdd':>6} | {'Dec tok/s':>9} | {'Time':>7}")
    print("-" * 72)
    for entry in sweep_results.values():
        ev = entry["eval"]
        ppl = ev.get("wikitext2", {}).get("perplexity", "-")
        arc_s = ev.get("arc_challenge", {}).get("accuracy", "-")
        vt_s = ev.get("synthetic", {}).get("variable_tracking", {}).get("overall_accuracy", "-")
        ma_s = ev.get("synthetic", {}).get("modular_addition", {}).get("overall_accuracy", "-")
        tps_s = entry.get("bench", {}).get("generation_uncached", {}).get("decode_tok_per_sec", "-")
        print(
            f"{entry['num_loops']:>3} | {entry['effective_depth']:>5} | {str(ppl):>7} | "
            f"{str(arc_s):>6} | {str(vt_s):>6} | {str(ma_s):>6} | {str(tps_s):>9} | "
            f"{_fmt_duration(entry['elapsed_sec']):>7}"
        )

    results: dict[str, Any] = {
        "version": "v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": cfg.run_name,
        "config": cfg.to_dict(),
        "environment": dev_info,
        "base_architecture": base_arch,
        "looped_architecture": {
            "prelude_layers": loop_cfg.prelude_layers,
            "core_layers": loop_cfg.core_layers,
            "coda_layers": loop_cfg.coda_layers,
            "core_init": loop_cfg.core_init,
            "total_params": looped_params,
            "total_params_millions": round(looped_params / 1e6, 2),
            "weights_memory_mb": round(looped_bytes / (1024 * 1024), 2),
        },
        "diagnostics": diagnostics,
        "sweep": sweep_results,
    }

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[v1] Saved results -> {out_path}")


if __name__ == "__main__":
    main()
