"""Tokenizer-agnostic log-likelihood choice scoring helper."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase


@torch.inference_mode()
def score_choices(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    choices: Sequence[str],
    device: torch.device,
    length_normalize: bool = True,
) -> tuple[int, list[float]]:
    """Score candidate continuation strings given a prompt.

    Runs one batched forward pass over all `(prompt + choice)` sequences so it
    works uniformly regardless of how a tokenizer splits digits or words.
    Returns `(best_idx, scores)`.
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    if not prompt_ids:
        raise ValueError("Prompt tokenized to an empty sequence.")

    sequences: list[list[int]] = []
    choice_lens: list[int] = []
    for choice in choices:
        full_ids = tokenizer.encode(prompt + choice, add_special_tokens=True)
        # Fallback if BPE merges across prompt/choice boundary unexpectedly
        if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
            choice_ids = tokenizer.encode(choice, add_special_tokens=False)
            full_ids = prompt_ids + choice_ids
        c_len = len(full_ids) - len(prompt_ids)
        if c_len <= 0:
            raise ValueError(f"Choice {choice!r} produced zero continuation tokens.")
        sequences.append(full_ids)
        choice_lens.append(c_len)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    max_len = max(len(s) for s in sequences)
    batch_size = len(sequences)

    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(sequences):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, : len(seq)] = 1

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs
    log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)

    p_len = len(prompt_ids)
    scores: list[float] = []
    for i, c_len in enumerate(choice_lens):
        # Continuation tokens sit at indices [p_len, p_len + c_len)
        target_tokens = input_ids[i, p_len : p_len + c_len]
        pred_log_probs = log_probs[i, p_len - 1 : p_len - 1 + c_len, :]
        token_lp = pred_log_probs.gather(dim=-1, index=target_tokens.unsqueeze(-1)).squeeze(-1)
        total_lp = float(token_lp.sum().item())
        scores.append(total_lp / c_len if length_normalize else total_lp)

    best_idx = max(range(len(scores)), key=lambda idx: scores[idx])
    return best_idx, scores
