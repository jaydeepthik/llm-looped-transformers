"""Minimal, pure-PyTorch LoRA adapter for `LoopedCausalLM.shared_core` (`v2`).

Keeping LoRA in ~50 lines avoids HF `PreTrainedModel` wrapper requirements,
keeps base weights frozen, and holds `A`/`B` in `float32` for stable AdamW updates.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Wraps a frozen `nn.Linear` with trainable low-rank `B @ A` matrices."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}.")
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.rank = rank
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        # Keep LoRA weights in fp32 for stable optimizer updates under fp16/bf16 backbones.
        self.lora_a = nn.Parameter(torch.empty((rank, base_layer.in_features), device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base_layer.out_features, rank), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_x = self.dropout(x).to(dtype=self.lora_a.dtype)
        delta = F.linear(F.linear(lora_x, self.lora_a), self.lora_b) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)


def inject_lora_into_core(
    shared_core: nn.ModuleList,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_names: tuple[str, ...] = DEFAULT_TARGET_MODULES,
) -> list[nn.Parameter]:
    """Replace matching `nn.Linear` modules inside `shared_core` with `LoRALinear`."""
    lora_params: list[nn.Parameter] = []
    for layer in shared_core:
        for parent_name, parent_mod in list(layer.named_modules()):
            for child_name, child_mod in list(parent_mod.named_children()):
                if child_name in target_names and isinstance(child_mod, nn.Linear):
                    wrapped = LoRALinear(child_mod, rank=rank, alpha=alpha, dropout=dropout)
                    setattr(parent_mod, child_name, wrapped)
                    lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


def extract_lora_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only trainable LoRA tensors (`lora_a`, `lora_b`) for compact checkpoints."""
    return {
        name: tensor.detach().cpu()
        for name, tensor in module.state_dict().items()
        if name.endswith(".lora_a") or name.endswith(".lora_b")
    }
