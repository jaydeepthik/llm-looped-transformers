"""Device, dtype, and memory utilities for Mac M3 (MPS), Colab (CUDA), and CPU."""

from __future__ import annotations

import gc
import platform
from typing import Any

import torch


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve the compute device (`cuda` -> `mps` -> `cpu` when `auto`)."""
    pref = preferred.lower().strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    if pref == "mps" and not (
        getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
    return torch.device(pref)


def resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    """Pick a safe floating-point dtype for the target device.

    On `auto`:
    - CUDA Ampere+ (bf16 supported): `bfloat16`
    - Older CUDA (e.g., Colab T4): `float16`
    - Apple MPS: `float16` (broadest op coverage for inference & uptraining)
    - CPU: `float32`
    """
    key = dtype_str.lower().strip()
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if key != "auto":
        if key not in mapping:
            raise ValueError(f"Unsupported dtype '{dtype_str}'. Expected auto/fp32/fp16/bf16.")
        return mapping[key]

    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous device execution for accurate timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def empty_cache(device: torch.device) -> None:
    """Release cached allocator memory and run Python GC."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def reset_peak_memory(device: torch.device) -> None:
    """Reset peak memory counters where supported."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def get_memory_stats_mb(device: torch.device) -> dict[str, float]:
    """Return current/peak allocated device memory in MB."""
    mb = 1024.0 * 1024.0
    if device.type == "cuda":
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(device) / mb, 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / mb, 2),
        }
    if device.type == "mps" and hasattr(torch, "mps"):
        stats: dict[str, float] = {
            "allocated_mb": round(torch.mps.current_allocated_memory() / mb, 2),
        }
        if hasattr(torch.mps, "driver_allocated_memory"):
            stats["driver_allocated_mb"] = round(torch.mps.driver_allocated_memory() / mb, 2)
        return stats
    return {}


def get_device_info(device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Collect hardware and PyTorch environment metadata for benchmark logs."""
    info: dict[str, Any] = {
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["device_name"] = props.name
        info["total_vram_gb"] = round(props.total_memory / (1024**3), 2)
    elif device.type == "mps":
        info["device_name"] = f"Apple Silicon MPS ({platform.machine()})"
    else:
        info["device_name"] = platform.processor() or platform.machine()
    return info
