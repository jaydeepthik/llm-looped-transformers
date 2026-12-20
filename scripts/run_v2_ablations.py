"""Run all valid v2 ablation combinations of (LoRA, LoopGate, StepEmb, InputInjection).

Total combinations: 2^4 - 1 = 15 (excludes the empty all-disabled case).
Each run writes its own JSON/checkpoint under `results/<model_slug>/v2/`.
Supports `--skip-existing`, `--dry-run`, `--only`, `--max-steps`, and `--no-traces`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from looped_llm.traces import build_run_output_dir


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


def _build_combinations(only: str | None) -> list[dict[str, Any]]:
    combos: list[dict[str, Any]] = []
    for use_lora, use_gate, use_step, use_anchor in itertools.product(
        [False, True], repeat=4
    ):
        if not any([use_lora, use_gate, use_step, use_anchor]):
            continue
        if only == "lora" and not use_lora:
            continue
        if only == "no_lora" and use_lora:
            continue

        parts: list[str] = []
        if use_lora:
            parts.append("lora")
        if use_gate:
            parts.append("gate")
        if use_step:
            parts.append("step")
        if use_anchor:
            parts.append("anchor")
        run_name = "v2_ablation_" + "_".join(parts)

        combos.append(
            {
                "run_name": run_name,
                "use_lora": use_lora,
                "use_gate": use_gate,
                "use_step": use_step,
                "use_anchor": use_anchor,
            }
        )
    return combos


def _build_cmd(
    combo: dict[str, Any],
    config_path: str,
    max_steps: int | None,
    no_traces: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/run_uptrain_v2.py",
        "--config",
        config_path,
        "--run-name",
        combo["run_name"],
    ]
    if not combo["use_lora"]:
        cmd.append("--no-lora")
    if not combo["use_gate"]:
        cmd.append("--no-loop-gate")
    if not combo["use_step"]:
        cmd.append("--no-step-emb")
    if not combo["use_anchor"]:
        cmd.append("--no-input-injection")
    if max_steps is not None:
        cmd.extend(["--max-steps", str(max_steps)])
    if no_traces:
        cmd.append("--no-traces")
    return cmd


def _print_summary_table(run_dir: Path, combos: list[dict[str, Any]]) -> None:
    print(f"\n=== v2 Ablation Summary ({run_dir}) ===")
    header = (
        f"{'Run Name':<32} | {'L':>1} {'G':>1} {'S':>1} {'A':>1} | "
        f"{'PPL@1':>6} {'PPL@4':>6} | {'ARC@1':>6} {'ARC@4':>6} | "
        f"{'VT@1':>5} {'VT@4':>5} | {'MA@1':>5} {'MA@4':>5} | {'Train':>7}"
    )
    print(header)
    print("-" * len(header))

    for combo in combos:
        json_path = run_dir / f"{combo['run_name']}.json"
        if not json_path.exists():
            continue
        res = json.loads(json_path.read_text(encoding="utf-8"))
        sweep = res.get("sweep", {})
        t1 = sweep.get("T_1", {}).get("eval", {})
        t4 = sweep.get("T_4", {}).get("eval", {})

        def _g(ev: dict[str, Any], *keys: str) -> str:
            cur: Any = ev
            for k in keys:
                if not isinstance(cur, dict) or k not in cur:
                    return "-"
                cur = cur[k]
            return f"{cur:.2f}" if isinstance(cur, float) and cur >= 10 else (f"{cur:.3f}" if isinstance(cur, float) else str(cur))

        flags = [
            "Y" if combo["use_lora"] else "-",
            "Y" if combo["use_gate"] else "-",
            "Y" if combo["use_step"] else "-",
            "Y" if combo["use_anchor"] else "-",
        ]
        train_sec = res.get("training", {}).get("elapsed_sec", 0.0)
        print(
            f"{combo['run_name']:<32} | {' '.join(flags):>7} | "
            f"{_g(t1, 'wikitext2', 'perplexity'):>6} {_g(t4, 'wikitext2', 'perplexity'):>6} | "
            f"{_g(t1, 'arc_challenge', 'accuracy'):>6} {_g(t4, 'arc_challenge', 'accuracy'):>6} | "
            f"{_g(t1, 'synthetic', 'variable_tracking', 'overall_accuracy'):>5} "
            f"{_g(t4, 'synthetic', 'variable_tracking', 'overall_accuracy'):>5} | "
            f"{_g(t1, 'synthetic', 'modular_addition', 'overall_accuracy'):>5} "
            f"{_g(t4, 'synthetic', 'modular_addition', 'overall_accuracy'):>5} | "
            f"{_fmt_duration(float(train_sec)):>7}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all v2 stabilizer/LoRA ablation combinations.")
    parser.add_argument("--config", type=str, default="configs/qwen3_0.6b_v2_mac.yaml")
    parser.add_argument("--max-steps", type=int, default=None, help="Override train.max_steps for every run.")
    parser.add_argument("--only", type=str, choices=["lora", "no_lora"], default=None, help="Filter combinations.")
    parser.add_argument("--no-traces", action="store_true", help="Skip JSONL trace files to keep output light.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs whose output JSON already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    model_name = raw.get("model", {}).get("name", "Qwen/Qwen3-0.6B")
    results_dir = raw.get("results_dir", "results")
    run_dir = build_run_output_dir(results_dir, model_name, version="v2")

    combos = _build_combinations(args.only)
    print(f"[ablations] Total combinations selected: {len(combos)} | config={args.config}")

    sweep_start = time.perf_counter()
    durations: list[float] = []

    for idx, combo in enumerate(combos, start=1):
        out_json = run_dir / f"{combo['run_name']}.json"
        if args.skip_existing and out_json.exists():
            print(f"[ablations] ({idx}/{len(combos)}) SKIP existing -> {combo['run_name']}")
            continue

        cmd = _build_cmd(combo, args.config, args.max_steps, args.no_traces)
        eta_str = (
            _fmt_duration((sum(durations) / len(durations)) * (len(combos) - idx + 1))
            if durations
            else "estimating..."
        )
        print(
            f"\n[ablations] ({idx}/{len(combos)}) RUN {combo['run_name']} | "
            f"elapsed={_fmt_duration(time.perf_counter() - sweep_start)} | eta={eta_str}"
        )
        print(f"[ablations] cmd: {' '.join(cmd)}")

        if args.dry_run:
            continue

        t0 = time.perf_counter()
        result = subprocess.run(cmd, check=False)
        elapsed = time.perf_counter() - t0
        durations.append(elapsed)
        if result.returncode != 0:
            print(f"[ablations] FAILED ({result.returncode}) -> {combo['run_name']} after {_fmt_duration(elapsed)}")
            sys.exit(result.returncode)
        print(f"[ablations] DONE {combo['run_name']} in {_fmt_duration(elapsed)}")

    if not args.dry_run:
        _print_summary_table(run_dir, combos)
        print(f"\n[ablations] Total wall time: {_fmt_duration(time.perf_counter() - sweep_start)}")


if __name__ == "__main__":
    main()
