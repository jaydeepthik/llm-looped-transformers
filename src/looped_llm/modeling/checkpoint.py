"""Load compact `v2` checkpoints (LoRA + LoopStabilizers) onto a base HF model."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from looped_llm.device import empty_cache
from looped_llm.loader import load_model_and_tokenizer
from looped_llm.modeling.looped import LoopedCausalLM, LoopedConfig
from looped_llm.modeling.stabilizers import StabilizerConfig
from looped_llm.training.lora import inject_lora_into_core


def load_looped_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
    cache_dir: str | Path | None = "models",
    model_name_override: str | None = None,
) -> tuple[LoopedCausalLM, Any, dict[str, Any]]:
    """Restore a `LoopedCausalLM` + tokenizer from a compact `v2` `.pt` checkpoint."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    model_name = model_name_override or ckpt["model_name"]

    base_model, tokenizer = load_model_and_tokenizer(
        model_name=model_name,
        device=device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        cache_dir=cache_dir,
    )

    loop_cfg = LoopedConfig(**ckpt["loop_config"])
    stab_raw = ckpt.get("stabilizer_config")
    stab_cfg = StabilizerConfig(**stab_raw) if stab_raw is not None else None

    looped = LoopedCausalLM.from_pretrained_model(
        base_model,
        loop_cfg,
        copy_weights=False,
        stabilizer_config=stab_cfg,
    )
    del base_model
    gc.collect()
    empty_cache(device)

    train_raw = ckpt.get("train_config") or {}
    lora_sd: dict[str, torch.Tensor] = ckpt.get("lora_state_dict") or {}
    if lora_sd:
        inject_lora_into_core(
            looped.shared_core,
            rank=int(train_raw.get("lora_rank", 8)),
            alpha=float(train_raw.get("lora_alpha", 16.0)),
            dropout=0.0,
        )
        # Load only LoRA A/B keys onto `shared_core` (strict=False keeps frozen base weights).
        core_sd = {
            k: v.to(device=device, dtype=torch.float32)
            for k, v in lora_sd.items()
        }
        missing, unexpected = looped.shared_core.load_state_dict(core_sd, strict=False)
        missing_lora = [k for k in missing if k.endswith(".lora_a") or k.endswith(".lora_b")]
        if missing_lora or unexpected:
            raise RuntimeError(
                f"LoRA checkpoint mismatch: missing={missing_lora}, unexpected={unexpected}"
            )

    stab_sd = ckpt.get("stabilizers_state_dict")
    if looped.stabilizers is not None and stab_sd is not None:
        looped.stabilizers.load_state_dict(
            {k: v.to(device=device, dtype=torch.float32) for k, v in stab_sd.items()}
        )

    looped.eval()
    meta = {
        "checkpoint_path": str(checkpoint_path),
        "run_name": ckpt.get("run_name"),
        "model_name": model_name,
        "loop_config": ckpt["loop_config"],
        "stabilizer_config": stab_raw,
        "train_config": train_raw,
        "has_lora": bool(lora_sd),
        "stabilizers_summary": looped.stabilizers.summary() if looped.stabilizers is not None else None,
    }
    return looped, tokenizer, meta
