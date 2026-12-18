"""Typed configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "HuggingFaceTB/SmolLM2-135M"
    device: str = "auto"
    dtype: str = "auto"
    attn_implementation: str = "sdpa"
    trust_remote_code: bool = False
    cache_dir: str | None = "models"


@dataclass
class EvalConfig:
    run_wikitext: bool = True
    wikitext_max_samples: int = 64
    wikitext_seq_len: int = 256
    run_synthetic: bool = True
    synthetic_samples_per_depth: int = 40
    synthetic_depths: list[int] = field(default_factory=lambda: [1, 2, 4, 6])
    run_arc: bool = True
    arc_max_samples: int = 50
    run_gsm8k: bool = False
    gsm8k_max_samples: int = 20
    gsm8k_max_new_tokens: int = 256
    dataset_cache_dir: str | None = ".hf_cache/datasets"
    save_traces: bool = True


def ensure_cache_dir(cache_dir: str | Path | None) -> str | None:
    """Create and return an absolute/string local cache directory if configured."""
    if not cache_dir:
        return None
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


@dataclass
class BenchConfig:
    prompt_len: int = 128
    gen_len: int = 64
    warmup_runs: int = 1
    timed_runs: int = 3


@dataclass
class RunConfig:
    run_name: str = "baseline_v0"
    seed: int = 42
    results_dir: str = "results"
    model: ModelConfig = field(default_factory=ModelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> RunConfig:
    """Load a YAML run config into typed dataclasses."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return RunConfig(
        run_name=raw.get("run_name", "baseline_v0"),
        seed=int(raw.get("seed", 42)),
        results_dir=raw.get("results_dir", "results"),
        model=ModelConfig(**(raw.get("model") or {})),
        eval=EvalConfig(**(raw.get("eval") or {})),
        bench=BenchConfig(**(raw.get("bench") or {})),
    )
