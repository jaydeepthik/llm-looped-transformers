"""HuggingFace model & tokenizer loading and architecture inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from looped_llm.config import ensure_cache_dir


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
    trust_remote_code: bool = False,
    cache_dir: str | Path | None = "models",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a HuggingFace causal LM onto `device` with safe tokenizer defaults."""
    resolved_cache = ensure_cache_dir(cache_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        cache_dir=resolved_cache,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": trust_remote_code,
        "cache_dir": resolved_cache,
    }
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.to(device)
    model.eval()
    return model, tokenizer


def inspect_model_architecture(model: PreTrainedModel) -> dict[str, Any]:
    """Extract parameter counts and decoder layer dimensions for logging."""
    cfg = model.config
    total_params = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return {
        "model_type": getattr(cfg, "model_type", type(model).__name__),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "intermediate_size": getattr(cfg, "intermediate_size", None),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "num_attention_heads": getattr(cfg, "num_attention_heads", None),
        "num_key_value_heads": getattr(cfg, "num_key_value_heads", None),
        "total_params": total_params,
        "total_params_millions": round(total_params / 1e6, 2),
        "weights_memory_mb": round(param_bytes / (1024 * 1024), 2),
    }
