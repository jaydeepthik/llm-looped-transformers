"""Looped-transformer uptraining loop (`v2`).

Features:
- Freezes the entire base model; trains only `shared_core` LoRA adapters and `LoopStabilizers`.
- Randomly samples loop count `T` per optimizer step so one model generalizes across depths.
- Optional deep supervision: applies `coda + norm + lm_head` at intermediate loop steps
  with increasing weights (t / sum(1..T)) so every iteration stays aligned with `coda`.
- Gradient clipping and non-finite (NaN/Inf) batch skipping for safe fp16 training on MPS/T4.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from looped_llm.modeling.looped import LoopedCausalLM
from looped_llm.training.data import IGNORE_INDEX, UptrainDataset, collate_uptrain_batch
from looped_llm.training.lora import inject_lora_into_core


@dataclass
class UptrainConfig:
    sample_loops: list[int] = field(default_factory=lambda: [1, 2, 3, 4])
    use_lora: bool = True
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lr: float = 1e-4
    stabilizer_lr: float = 5e-3
    weight_decay: float = 0.01
    batch_size: int = 2
    grad_accum_steps: int = 4
    max_steps: int = 120
    grad_clip: float = 1.0
    use_deep_supervision: bool = False
    log_every: int = 10


def _shift_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def compute_loop_loss(
    model: LoopedCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    num_loops: int,
    use_deep_supervision: bool = False,
) -> torch.Tensor:
    """Compute final-step (or loop-weighted intermediate) causal LM cross-entropy."""
    if not use_deep_supervision or num_loops == 1:
        out = model(input_ids=input_ids, attention_mask=attention_mask, num_loops=num_loops)
        return _shift_cross_entropy(out.logits, labels)

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        num_loops=num_loops,
        return_loop_states=True,
    )
    assert out.loop_states is not None

    # Weighted sum over loop outputs t = 1..T (later loops weighted higher).
    weight_sum = sum(range(1, num_loops + 1))
    total_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)

    seq_len = input_ids.shape[1]
    batch_size = input_ids.shape[0]
    from looped_llm.modeling.looped import _build_4d_causal_mask, _compute_position_ids

    position_ids = _compute_position_ids(attention_mask, seq_len, batch_size, input_ids.device)
    cache_position = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
    h_dtype = out.loop_states[-1].dtype
    position_embeddings = model.rotary_emb(out.loop_states[-1], position_ids)
    causal_mask = _build_4d_causal_mask(
        attention_mask=attention_mask,
        seq_len=seq_len,
        batch_size=batch_size,
        dtype=h_dtype,
        device=input_ids.device,
    )

    for t in range(1, num_loops + 1):
        w_t = t / weight_sum
        if t == num_loops:
            step_logits = out.logits
        else:
            h_t = model._run_layers(
                model.coda,
                out.loop_states[t],
                causal_mask,
                position_ids,
                position_embeddings,
                cache_position,
            )
            step_logits = model.lm_head(model.norm(h_t))
        total_loss = total_loss + w_t * _shift_cross_entropy(step_logits, labels)

    return total_loss


def uptrain_looped_model(
    model: LoopedCausalLM,
    dataset: UptrainDataset,
    pad_token_id: int,
    device: torch.device,
    train_cfg: UptrainConfig,
    seed: int = 42,
) -> dict[str, Any]:
    """Freeze base weights, attach LoRA to `shared_core`, and run uptraining."""
    for p in model.parameters():
        p.requires_grad = False

    lora_params: list[torch.Tensor] = []
    if train_cfg.use_lora:
        lora_params = inject_lora_into_core(
            model.shared_core,
            rank=train_cfg.lora_rank,
            alpha=train_cfg.lora_alpha,
            dropout=train_cfg.lora_dropout,
        )
    stabilizer_params: list[torch.Tensor] = []
    if model.stabilizers is not None:
        for p in model.stabilizers.parameters():
            p.requires_grad = True
            stabilizer_params.append(p)

    if not lora_params and not stabilizer_params:
        raise ValueError("Nothing to train: both use_lora and stabilizers are disabled.")

    param_groups: list[dict[str, Any]] = []
    if lora_params:
        param_groups.append(
            {"params": lora_params, "lr": train_cfg.lr, "weight_decay": train_cfg.weight_decay}
        )
    if stabilizer_params:
        param_groups.append(
            {"params": stabilizer_params, "lr": train_cfg.stabilizer_lr, "weight_decay": 0.0}
        )

    optimizer = torch.optim.AdamW(param_groups)
    loader = DataLoader(
        dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_uptrain_batch(batch, pad_token_id=pad_token_id),
    )
    data_iter = iter(loader)
    rng = random.Random(seed)

    model.train()
    history: list[dict[str, Any]] = []
    skipped_nonfinite = 0
    start_time = time.perf_counter()

    pbar = tqdm(range(1, train_cfg.max_steps + 1), desc="v2 uptrain")
    for step in pbar:
        optimizer.zero_grad(set_to_none=True)
        # Sample one loop count T per optimizer step (curriculum/random-depth).
        num_loops = rng.choice(train_cfg.sample_loops)
        step_loss = 0.0
        step_valid = True

        for _ in range(train_cfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Skip micro-batches with zero valid label tokens.
            if int((labels[:, 1:] != IGNORE_INDEX).sum().item()) == 0:
                continue

            loss = compute_loop_loss(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                num_loops=num_loops,
                use_deep_supervision=train_cfg.use_deep_supervision,
            )
            if not torch.isfinite(loss):
                step_valid = False
                break

            scaled_loss = loss / train_cfg.grad_accum_steps
            scaled_loss.backward()
            step_loss += float(scaled_loss.item())

        if not step_valid:
            skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        all_trainable = lora_params + stabilizer_params
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, train_cfg.grad_clip).item())
        if not (grad_norm == grad_norm and grad_norm < float("inf")):
            skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.step()
        pbar.set_postfix(loss=f"{step_loss:.3f}", T=num_loops, gnorm=f"{grad_norm:.2f}")

        if step == 1 or step % train_cfg.log_every == 0 or step == train_cfg.max_steps:
            entry: dict[str, Any] = {
                "step": step,
                "num_loops": num_loops,
                "loss": round(step_loss, 4),
                "grad_norm": round(grad_norm, 4),
                "elapsed_sec": round(time.perf_counter() - start_time, 2),
            }
            if model.stabilizers is not None:
                entry["stabilizers"] = model.stabilizers.summary()
            history.append(entry)

    model.eval()
    return {
        "max_steps": train_cfg.max_steps,
        "skipped_nonfinite": skipped_nonfinite,
        "elapsed_sec": round(time.perf_counter() - start_time, 2),
        "lora_trainable_params": sum(p.numel() for p in lora_params),
        "stabilizer_trainable_params": sum(p.numel() for p in stabilizer_params),
        "total_trainable_params": sum(p.numel() for p in lora_params + stabilizer_params),
        "final_stabilizers": model.stabilizers.summary() if model.stabilizers is not None else None,
        "history": history,
    }
