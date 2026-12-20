"""Disjoint uptraining dataset builder (`v2`).

Combines:
1. General LM chunks from `Salesforce/wikitext` (`wikitext-2-raw-v1`, **`train`** split;
   strictly disjoint from the `test` split used in `v0`/`v1` eval).
2. Synthetic multi-step reasoning (`variable_tracking` + `modular_addition`) generated
   with a separate training seed (`eval_seed + 100_000`) and answer-only loss masking
   (`labels = -100` on prompt tokens so gradients focus on computing the answer).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from looped_llm.config import ensure_cache_dir
from looped_llm.eval.synthetic import (
    generate_modular_addition_examples,
    generate_variable_tracking_examples,
)

IGNORE_INDEX = -100


@dataclass
class TokenSample:
    input_ids: list[int]
    labels: list[int]
    source: str  # "lm" or "synthetic"


def build_wikitext_train_samples(
    tokenizer: PreTrainedTokenizerBase,
    max_samples: int = 256,
    seq_len: int = 256,
    cache_dir: str | Path | None = ".hf_cache/datasets",
) -> list[TokenSample]:
    """Pack WikiText-2 `train` split into fixed-length next-token LM samples."""
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="train",
        cache_dir=ensure_cache_dir(cache_dir),
    )
    texts = [row["text"] for row in ds if row["text"].strip()]
    joined = "\n\n".join(texts[: max_samples * 6])
    all_ids = tokenizer.encode(joined, add_special_tokens=False)

    samples: list[TokenSample] = []
    for start in range(0, len(all_ids) - seq_len + 1, seq_len):
        chunk = all_ids[start : start + seq_len]
        samples.append(TokenSample(input_ids=chunk, labels=chunk.copy(), source="lm"))
        if len(samples) >= max_samples:
            break
    return samples


def build_synthetic_train_samples(
    tokenizer: PreTrainedTokenizerBase,
    depths: Sequence[int] = (1, 2, 3, 4),
    samples_per_depth: int = 40,
    seed: int = 100_042,
    max_seq_len: int = 256,
) -> list[TokenSample]:
    """Build answer-masked synthetic reasoning samples using a disjoint training seed."""
    samples: list[TokenSample] = []
    for depth in depths:
        examples = generate_variable_tracking_examples(
            depth=depth, num_samples=samples_per_depth, seed=seed
        ) + generate_modular_addition_examples(
            depth=depth, num_samples=samples_per_depth, seed=seed
        )
        for ex in examples:
            prompt_ids = tokenizer.encode(ex.prompt, add_special_tokens=True)
            full_ids = tokenizer.encode(ex.prompt + ex.answer, add_special_tokens=True)
            # Handle BPE merges across the prompt/answer boundary cleanly
            if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
                ans_ids = tokenizer.encode(ex.answer, add_special_tokens=False)
                full_ids = prompt_ids + ans_ids

            if len(full_ids) > max_seq_len:
                continue

            labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            samples.append(TokenSample(input_ids=full_ids, labels=labels, source="synthetic"))
    return samples


class UptrainDataset(Dataset[TokenSample]):
    """Shuffled mixture of LM and synthetic samples."""

    def __init__(self, samples: list[TokenSample], seed: int = 100_042) -> None:
        self.samples = list(samples)
        random.Random(seed).shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> TokenSample:
        return self.samples[idx]


def collate_uptrain_batch(
    batch: list[TokenSample],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Right-pad a batch of `TokenSample`s for causal LM training."""
    max_len = max(len(s.input_ids) for s in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    labels = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=torch.long)

    for i, sample in enumerate(batch):
        length = len(sample.input_ids)
        input_ids[i, :length] = torch.tensor(sample.input_ids, dtype=torch.long)
        attention_mask[i, :length] = 1
        labels[i, :length] = torch.tensor(sample.labels, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
