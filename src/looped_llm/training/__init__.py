"""Uptraining utilities for looped transformers (`v2`)."""

from looped_llm.training.data import (
    TokenSample,
    UptrainDataset,
    build_synthetic_train_samples,
    build_wikitext_train_samples,
    collate_uptrain_batch,
)

from looped_llm.training.lora import LoRALinear, extract_lora_state_dict, inject_lora_into_core
from looped_llm.training.trainer import UptrainConfig, compute_loop_loss, uptrain_looped_model

__all__ = [
    "LoRALinear",
    "TokenSample",
    "UptrainConfig",
    "UptrainDataset",
    "build_synthetic_train_samples",
    "build_wikitext_train_samples",
    "collate_uptrain_batch",
    "compute_loop_loss",
    "extract_lora_state_dict",
    "inject_lora_into_core",
    "uptrain_looped_model",
]
