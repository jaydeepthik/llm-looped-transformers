"""Perplexity evaluation on WikiText-2 or custom token chunks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from looped_llm.config import ensure_cache_dir


@torch.inference_mode()
def evaluate_token_chunks_perplexity(
    model: PreTrainedModel,
    chunks: list[torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    """Compute exact token-weighted NLL and perplexity over 1D token chunks."""
    total_nll = 0.0
    total_tokens = 0

    for chunk in tqdm(chunks, desc="WikiText-2", leave=False, disable=len(chunks) < 2):
        if chunk.numel() < 2:
            continue
        input_ids = chunk.unsqueeze(0).to(device)
        outputs = model(input_ids=input_ids)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        shift_logits = logits[:, :-1, :].float()
        shift_labels = input_ids[:, 1:]
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tokens += int(shift_labels.numel())

    if total_tokens == 0:
        raise ValueError("No valid tokens found for perplexity evaluation.")

    mean_nll = total_nll / total_tokens
    return {
        "nll": round(mean_nll, 4),
        "perplexity": round(math.exp(min(mean_nll, 20.0)), 4),
        "num_tokens": total_tokens,
        "num_chunks": len(chunks),
    }


def evaluate_wikitext2(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_samples: int = 64,
    seq_len: int = 256,
    cache_dir: str | Path | None = ".hf_cache/datasets",
) -> dict[str, Any]:
    """Load WikiText-2 validation/test slice and evaluate perplexity."""
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
        cache_dir=ensure_cache_dir(cache_dir),
    )
    texts = [row["text"] for row in ds if row["text"].strip()]
    joined = "\n\n".join(texts[: max_samples * 4])
    all_ids = tokenizer.encode(joined, add_special_tokens=False)

    chunks: list[torch.Tensor] = []
    for start in range(0, len(all_ids) - seq_len + 1, seq_len):
        chunks.append(torch.tensor(all_ids[start : start + seq_len], dtype=torch.long))
        if len(chunks) >= max_samples:
            break

    if not chunks and len(all_ids) >= 2:
        chunks.append(torch.tensor(all_ids[:seq_len], dtype=torch.long))

    metrics = evaluate_token_chunks_perplexity(model, chunks, device)
    metrics["dataset"] = "Salesforce/wikitext:wikitext-2-raw-v1:test"
    metrics["seq_len"] = seq_len
    return metrics
