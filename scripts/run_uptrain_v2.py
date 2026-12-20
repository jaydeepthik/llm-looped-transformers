"""CLI entrypoint for v2 uptraining (LoopStabilizers + shared-core LoRA) and evaluation."""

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
import yaml

from looped_llm.bench.diagnostics import run_loop_diagnostics_on_prompt
from looped_llm.bench.metrics import benchmark_generation
from looped_llm.config import BenchConfig, EvalConfig, ModelConfig
from looped_llm.device import empty_cache, get_device_info, resolve_device, resolve_dtype
from looped_llm.eval.perplexity import evaluate_wikitext2
from looped_llm.eval.reasoning import evaluate_arc_challenge
from looped_llm.eval.synthetic import evaluate_synthetic_suite
from looped_llm.loader import inspect_model_architecture, load_model_and_tokenizer
from looped_llm.modeling import LoopedCausalLM, LoopedConfig, StabilizerConfig
from looped_llm.traces import TraceLogger, build_run_output_dir
from looped_llm.training import (
    UptrainConfig,
    UptrainDataset,
    build_synthetic_train_samples,
    build_wikitext_train_samples,
    extract_lora_state_dict,
    uptrain_looped_model,
)


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v2 looped transformer uptraining & sweep eval.")
    parser.add_argument("--config", type=str, default="configs/qwen3_0.6b_v2_mac.yaml")
    parser.add_argument("--run-name", type=str, default=None, help="Override run_name (keeps ablation outputs separate).")
    parser.add_argument("--max-steps", type=int, default=None, help="Override train.max_steps.")
    parser.add_argument("--device", type=str, default=None, help="Override model.device.")
    parser.add_argument("--dtype", type=str, default=None, help="Override model.dtype.")
    parser.add_argument("--no-lora", action="store_true", help="Train only LoopStabilizers without LoRA.")
    parser.add_argument("--no-loop-gate", action="store_true", help="Disable Loop Gate stabilizer.")
    parser.add_argument("--no-step-emb", action="store_true", help="Disable Step Embedding stabilizer.")
    parser.add_argument("--no-input-injection", action="store_true", help="Disable Input Injection (anchor) stabilizer.")
    parser.add_argument("--no-traces", action="store_true", help="Disable JSONL trace logging.")
    return parser.parse_args()


def main() -> None:
    run_start = time.perf_counter()
    args = parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    run_name = args.run_name or raw.get("run_name", "qwen3_0.6b_v2")
    seed = int(raw.get("seed", 42))
    results_dir = raw.get("results_dir", "results")

    model_cfg = ModelConfig(**(raw.get("model") or {}))
    if args.device:
        model_cfg.device = args.device
    if args.dtype:
        model_cfg.dtype = args.dtype

    eval_cfg = EvalConfig(**(raw.get("eval") or {}))
    if args.no_traces:
        eval_cfg.save_traces = False
    bench_cfg = BenchConfig(**(raw.get("bench") or {}))

    loop_raw = raw.get("loop") or {}
    sweep_loops = list(loop_raw.pop("sweep_loops", [1, 2, 3, 4]))
    run_bench = bool(loop_raw.pop("run_bench", True))
    diagnostic_top_k = int(loop_raw.pop("diagnostic_top_k", 5))
    diagnostic_prompts = list(
        loop_raw.pop(
            "diagnostic_prompts",
            [
                "Track the variable assignments and return only the final single digit.\nv0 = 7; v1 = v0; v2 = v1.\nWhat is v2? Answer: ",
                "Compute the sum modulo 10 and return only the final single digit (0-9).\nExpression: (4 + 8 + 5) mod 10\nAnswer: ",
            ],
        )
    )
    loop_cfg = LoopedConfig(**loop_raw)
    stab_cfg = StabilizerConfig(**(raw.get("stabilizers") or {}))
    if args.no_loop_gate:
        stab_cfg.use_loop_gate = False
    if args.no_step_emb:
        stab_cfg.use_step_emb = False
    if args.no_input_injection:
        stab_cfg.use_input_injection = False

    data_raw = raw.get("data") or {}
    train_raw = raw.get("train") or {}
    if args.max_steps is not None:
        train_raw["max_steps"] = args.max_steps
    if args.no_lora:
        train_raw["use_lora"] = False
    train_cfg = UptrainConfig(**train_raw)

    torch.manual_seed(seed)
    device = resolve_device(model_cfg.device)
    dtype = resolve_dtype(model_cfg.dtype, device)
    dev_info = get_device_info(device, dtype)

    print(f"[v2] Run: {run_name}")
    print(f"[v2] Device: {dev_info}")
    print(f"[v2] Loading base model: {model_cfg.name}")

    base_model, tokenizer = load_model_and_tokenizer(
        model_name=model_cfg.name,
        device=device,
        dtype=dtype,
        attn_implementation=model_cfg.attn_implementation,
        trust_remote_code=model_cfg.trust_remote_code,
        cache_dir=model_cfg.cache_dir,
    )
    base_arch = inspect_model_architecture(base_model)

    looped = LoopedCausalLM.from_pretrained_model(
        base_model,
        loop_cfg,
        copy_weights=False,
        stabilizer_config=stab_cfg,
    )
    del base_model
    gc.collect()
    empty_cache(device)

    print(
        f"[v2] Looped split: {loop_cfg.prelude_layers}+{loop_cfg.core_layers}+{loop_cfg.coda_layers} "
        f"({loop_cfg.core_init}) | stabilizers={stab_cfg}"
    )

    # 1. Build strictly disjoint training dataset (WikiText-2 `train` + separate synthetic seed)
    t0 = time.perf_counter()
    lm_samples = build_wikitext_train_samples(
        tokenizer=tokenizer,
        max_samples=int(data_raw.get("wikitext_train_samples", 256)),
        seq_len=int(data_raw.get("train_seq_len", 256)),
        cache_dir=eval_cfg.dataset_cache_dir,
    )
    syn_samples = build_synthetic_train_samples(
        tokenizer=tokenizer,
        depths=list(data_raw.get("synthetic_train_depths", [1, 2, 3, 4])),
        samples_per_depth=int(data_raw.get("synthetic_train_samples_per_depth", 40)),
        seed=int(data_raw.get("synthetic_train_seed", seed + 100_000)),
        max_seq_len=int(data_raw.get("train_seq_len", 256)),
    )
    dataset = UptrainDataset(lm_samples + syn_samples, seed=seed + 100_000)
    print(
        f"[v2] Built train dataset in {_fmt_duration(time.perf_counter() - t0)}: "
        f"lm={len(lm_samples)}, synthetic={len(syn_samples)}, total={len(dataset)}"
    )

    # 2. Uptrain (LoRA on shared_core + full LoopStabilizers)
    print(
        f"[v2] Starting uptraining: max_steps={train_cfg.max_steps}, "
        f"batch={train_cfg.batch_size}x{train_cfg.grad_accum_steps}, "
        f"sample_loops={train_cfg.sample_loops}, deep_sup={train_cfg.use_deep_supervision}"
    )
    train_summary = uptrain_looped_model(
        model=looped,
        dataset=dataset,
        pad_token_id=int(tokenizer.pad_token_id or 0),
        device=device,
        train_cfg=train_cfg,
        seed=seed,
    )
    print(
        f"[v2] Training done in {_fmt_duration(train_summary['elapsed_sec'])} | "
        f"trainable={train_summary['total_trainable_params']:,} "
        f"(lora={train_summary['lora_trainable_params']:,}, stab={train_summary['stabilizer_trainable_params']:,}) | "
        f"skipped_nan={train_summary['skipped_nonfinite']}"
    )
    print(f"[v2] Final stabilizers: {train_summary['final_stabilizers']}")

    run_dir = build_run_output_dir(results_dir, model_cfg.name, version="v2")
    ckpt_path = run_dir / "checkpoints" / f"{run_name}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_name": run_name,
            "model_name": model_cfg.name,
            "loop_config": loop_cfg.__dict__,
            "stabilizer_config": stab_cfg.__dict__,
            "train_config": train_cfg.__dict__,
            "lora_state_dict": extract_lora_state_dict(looped.shared_core),
            "stabilizers_state_dict": (
                {k: v.detach().cpu() for k, v in looped.stabilizers.state_dict().items()}
                if looped.stabilizers is not None
                else None
            ),
        },
        ckpt_path,
    )
    print(f"[v2] Saved compact checkpoint -> {ckpt_path}")

    # 3. Diagnostics & aligned sweep evaluation across T
    max_loops = max(sweep_loops)
    diagnostics = [
        run_loop_diagnostics_on_prompt(
            model=looped,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            num_loops=max_loops,
            top_k=diagnostic_top_k,
        )
        for prompt in diagnostic_prompts
    ]

    sweep_results: dict[str, Any] = {}
    sweep_start = time.perf_counter()
    t_durations: list[float] = []
    num_t = len(sweep_loops)

    for step_idx, t in enumerate(sweep_loops, start=1):
        t_iter_start = time.perf_counter()
        looped.loop_config.num_loops = t
        eff_depth = looped.loop_config.effective_depth(t)

        elapsed_total = time.perf_counter() - sweep_start
        eta_str = (
            _fmt_duration((sum(t_durations) / len(t_durations)) * (num_t - step_idx + 1))
            if t_durations
            else "estimating..."
        )
        print(
            f"\n[v2] === Eval T={t} ({step_idx}/{num_t}, eff_depth={eff_depth}) | "
            f"elapsed={_fmt_duration(elapsed_total)} | eta={eta_str} ==="
        )

        trace_path = run_dir / "traces" / f"{run_name}_T{t}.jsonl" if eval_cfg.save_traces else None
        t_eval: dict[str, Any] = {}
        with TraceLogger(trace_path, enabled=eval_cfg.save_traces) as tracer:
            if eval_cfg.run_synthetic:
                t_eval["synthetic"] = evaluate_synthetic_suite(
                    model=looped,  # type: ignore[arg-type]
                    tokenizer=tokenizer,
                    device=device,
                    depths=eval_cfg.synthetic_depths,
                    samples_per_depth=eval_cfg.synthetic_samples_per_depth,
                    seed=seed,
                    tracer=tracer,
                )
            if eval_cfg.run_wikitext:
                t_eval["wikitext2"] = evaluate_wikitext2(
                    model=looped,  # type: ignore[arg-type]
                    tokenizer=tokenizer,
                    device=device,
                    max_samples=eval_cfg.wikitext_max_samples,
                    seq_len=eval_cfg.wikitext_seq_len,
                    cache_dir=eval_cfg.dataset_cache_dir,
                )
            if eval_cfg.run_arc:
                t_eval["arc_challenge"] = evaluate_arc_challenge(
                    model=looped,  # type: ignore[arg-type]
                    tokenizer=tokenizer,
                    device=device,
                    max_samples=eval_cfg.arc_max_samples,
                    cache_dir=eval_cfg.dataset_cache_dir,
                    tracer=tracer,
                )
            trace_count = tracer.count

        t_bench: dict[str, Any] = {}
        if run_bench:
            t_bench["generation_uncached"] = benchmark_generation(
                model=looped,  # type: ignore[arg-type]
                device=device,
                prompt_len=bench_cfg.prompt_len,
                gen_len=bench_cfg.gen_len,
                warmup_runs=bench_cfg.warmup_runs,
                timed_runs=bench_cfg.timed_runs,
                use_cache=False,
            )

        iter_elapsed = time.perf_counter() - t_iter_start
        t_durations.append(iter_elapsed)
        sweep_results[f"T_{t}"] = {
            "num_loops": t,
            "effective_depth": eff_depth,
            "elapsed_sec": round(iter_elapsed, 2),
            "trace_file": str(trace_path) if trace_path is not None else None,
            "trace_count": trace_count,
            "eval": t_eval,
            "bench": t_bench,
        }

    total_elapsed = time.perf_counter() - run_start
    print(f"\n[v2] === Summary ({run_name}) | total={_fmt_duration(total_elapsed)} ===")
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

    out_path = run_dir / f"{run_name}.json"
    results = {
        "version": "v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "config": raw,
        "environment": dev_info,
        "base_architecture": base_arch,
        "checkpoint_file": str(ckpt_path),
        "training": train_summary,
        "diagnostics": diagnostics,
        "sweep": sweep_results,
    }
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[v2] Saved results -> {out_path}")


if __name__ == "__main__":
    main()
