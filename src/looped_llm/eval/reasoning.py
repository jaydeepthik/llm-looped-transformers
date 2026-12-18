"""Real-world small-model reasoning evaluations (ARC-Challenge & GSM8K)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from looped_llm.config import ensure_cache_dir
from looped_llm.eval.scoring import score_choices
from looped_llm.traces import TraceLogger

_ANSWER_KEY_MAP = {"1": 0, "2": 1, "3": 2, "4": 3, "A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def extract_numeric_answer(text: str) -> str | None:
    """Extract final numeric answer from GSM8K-style output (`####`, `\\boxed{}`, or last number)."""
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        candidate = boxed[-1].replace(",", "").strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?", candidate)
        if nums:
            return _normalize_number(nums[-1])

    hash_match = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if hash_match:
        return _normalize_number(hash_match[-1].replace(",", ""))

    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if nums:
        return _normalize_number(nums[-1].replace(",", ""))
    return None


def _normalize_number(raw: str) -> str:
    try:
        val = float(raw)
        if val.is_integer():
            return str(int(val))
        return str(val)
    except ValueError:
        return raw.strip()


def evaluate_arc_challenge(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_samples: int = 100,
    cache_dir: str | Path | None = ".hf_cache/datasets",
    tracer: TraceLogger | None = None,
) -> dict[str, Any]:
    """Evaluate ARC-Challenge using length-normalized choice log-likelihood."""
    from datasets import load_dataset

    ds = load_dataset(
        "allenai/ai2_arc",
        "ARC-Challenge",
        split="test",
        cache_dir=ensure_cache_dir(cache_dir),
    )
    if max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    correct = 0
    total = 0
    for idx, row in enumerate(tqdm(ds, desc="ARC-Challenge", leave=False)):
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        answer_key = row["answerKey"].strip()
        if answer_key in labels:
            gold_idx = labels.index(answer_key)
        elif answer_key in _ANSWER_KEY_MAP and _ANSWER_KEY_MAP[answer_key] < len(texts):
            gold_idx = _ANSWER_KEY_MAP[answer_key]
        else:
            continue

        prompt = f"Question: {row['question'].strip()}\nAnswer:"
        choices = [f" {c.strip()}" for c in texts]
        pred_idx, scores = score_choices(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            choices=choices,
            device=device,
            length_normalize=True,
        )
        is_correct = pred_idx == gold_idx
        if is_correct:
            correct += 1
        total += 1
        if tracer is not None:
            tracer.log(
                "arc_challenge",
                {
                    "index": idx,
                    "question": row["question"].strip(),
                    "labels": labels,
                    "choices": texts,
                    "gold_idx": gold_idx,
                    "pred_idx": pred_idx,
                    "correct": is_correct,
                    "scores": [round(s, 4) for s in scores],
                },
            )

    return {
        "dataset": "allenai/ai2_arc:ARC-Challenge:test",
        "accuracy": round(correct / max(total, 1), 4),
        "correct": correct,
        "total": total,
    }


@torch.inference_mode()
def evaluate_gsm8k(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_samples: int = 50,
    max_new_tokens: int = 256,
    cache_dir: str | Path | None = ".hf_cache/datasets",
    tracer: TraceLogger | None = None,
) -> dict[str, Any]:
    """Evaluate GSM8K via greedy generation and numeric answer extraction."""
    from datasets import load_dataset

    ds = load_dataset(
        "openai/gsm8k",
        "main",
        split="test",
        cache_dir=ensure_cache_dir(cache_dir),
    )
    if max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    correct = 0
    total = 0
    for idx, row in enumerate(tqdm(ds, desc="GSM8K", leave=False)):
        gold = extract_numeric_answer(row["answer"])
        if gold is None:
            continue

        prompt_text = (
            "Solve the math problem step by step and end with '#### <final_number>'.\n\n"
            f"Question: {row['question'].strip()}\nSolution:"
        )
        if getattr(tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt_text}]
            template_kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            # Qwen3 supports enable_thinking=False for direct budget-controlled baselines
            try:
                formatted = tokenizer.apply_chat_template(
                    messages, enable_thinking=False, **template_kwargs
                )
            except TypeError:
                formatted = tokenizer.apply_chat_template(messages, **template_kwargs)
        else:
            formatted = prompt_text

        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen_ids = out_ids[0, prompt_len:]
        num_generated = int(gen_ids.numel())
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred = extract_numeric_answer(gen_text)
        is_correct = pred == gold
        if is_correct:
            correct += 1
        total += 1
        if tracer is not None:
            eos_id = tokenizer.eos_token_id
            ended_with_eos = bool(num_generated > 0 and eos_id is not None and int(gen_ids[-1].item()) == eos_id)
            raw_gen_with_special = tokenizer.decode(gen_ids, skip_special_tokens=False)
            complete_response = tokenizer.decode(out_ids[0], skip_special_tokens=False)
            tracer.log(
                "gsm8k",
                {
                    "index": idx,
                    "question": row["question"].strip(),
                    "prompt": formatted,
                    "gold": gold,
                    "pred": pred,
                    "correct": is_correct,
                    "num_generated_tokens": num_generated,
                    "hit_max_tokens": num_generated >= max_new_tokens and not ended_with_eos,
                    "raw_generation": gen_text,
                    "raw_generation_with_special_tokens": raw_gen_with_special,
                    "complete_response": complete_response,
                    "gold_solution": row["answer"],
                },
            )

    return {
        "dataset": "openai/gsm8k:main:test",
        "accuracy": round(correct / max(total, 1), 4),
        "correct": correct,
        "total": total,
        "max_new_tokens": max_new_tokens,
    }
