"""Per-model results directory layout and JSONL trace logging."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def model_slug(model_name: str) -> str:
    """Convert a Hugging Face model id like `Qwen/Qwen3-0.6B` into a safe folder name."""
    cleaned = model_name.strip().replace("/", "__")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)


def build_run_output_dir(
    base_results_dir: str | Path,
    model_name: str,
    version: str = "v0",
) -> Path:
    """Return `results/<model_slug>/<version>/`, creating it if needed."""
    out_dir = Path(base_results_dir) / model_slug(model_name) / version
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


class TraceLogger:
    """Append-flush JSONL logger for per-example predictions and generations."""

    def __init__(self, trace_path: str | Path | None, enabled: bool = True) -> None:
        self.enabled = bool(enabled and trace_path is not None)
        self.path = Path(trace_path) if trace_path is not None else None
        self._fp = None
        self.count = 0

        if self.enabled and self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self.path.open("w", encoding="utf-8")

    def log(self, task: str, record: dict[str, Any]) -> None:
        """Write one structured trace line and flush immediately."""
        if not self.enabled or self._fp is None:
            return
        payload = {"task": task, **record}
        self._fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._fp.flush()
        self.count += 1

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> TraceLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
