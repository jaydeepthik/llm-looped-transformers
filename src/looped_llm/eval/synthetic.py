"""Depth-sensitive synthetic reasoning benchmarks.

These tasks parameterize multi-step state tracking and arithmetic depth so we can
directly observe how looped iterations T affect shallow vs. deep reasoning.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from looped_llm.eval.scoring import score_choices
from looped_llm.traces import TraceLogger

DIGIT_CHOICES = [str(d) for d in range(10)]


@dataclass
class SyntheticExample:
    prompt: str
    answer: str
    depth: int
    task: str


def generate_variable_tracking_examples(
    depth: int,
    num_samples: int,
    seed: int = 42,
    num_distractors: int = 2,
) -> list[SyntheticExample]:
    """Generate multi-hop variable alias chains ending in a single-digit query."""
    rng = random.Random(seed + depth * 1009)
    var_pool = [f"v{i}" for i in range(depth + num_distractors + 4)]
    examples: list[SyntheticExample] = []

    for _ in range(num_samples):
        names = rng.sample(var_pool, depth + 1 + num_distractors)
        chain = names[: depth + 1]
        distractors = names[depth + 1 :]

        init_val = rng.randint(0, 9)
        statements = [f"{chain[0]} = {init_val}"]
        for i in range(1, len(chain)):
            statements.append(f"{chain[i]} = {chain[i - 1]}")

        for d_var in distractors:
            d_val = rng.randint(0, 9)
            insert_pos = rng.randint(0, len(statements))
            statements.insert(insert_pos, f"{d_var} = {d_val}")

        body = "; ".join(statements)
        prompt = (
            "Track the variable assignments and return only the final single digit.\n"
            f"{body}.\n"
            f"What is {chain[-1]}? Answer: "
        )
        examples.append(
            SyntheticExample(
                prompt=prompt,
                answer=str(init_val),
                depth=depth,
                task="variable_tracking",
            )
        )
    return examples


def generate_modular_addition_examples(
    depth: int,
    num_samples: int,
    seed: int = 42,
) -> list[SyntheticExample]:
    """Generate running-sum modulo 10 problems with `depth` addition steps."""
    rng = random.Random(seed + depth * 2027)
    examples: list[SyntheticExample] = []

    for _ in range(num_samples):
        start = rng.randint(0, 9)
        ops = [rng.randint(1, 9) for _ in range(depth)]
        total = (start + sum(ops)) % 10
        expr = " + ".join([str(start)] + [str(x) for x in ops])
        prompt = (
            "Compute the sum modulo 10 and return only the final single digit (0-9).\n"
            f"Expression: ({expr}) mod 10\n"
            "Answer: "
        )
        examples.append(
            SyntheticExample(
                prompt=prompt,
                answer=str(total),
                depth=depth,
                task="modular_addition",
            )
        )
    return examples


def evaluate_synthetic_suite(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    depths: Sequence[int] = (1, 2, 4, 6),
    samples_per_depth: int = 40,
    seed: int = 42,
    tracer: TraceLogger | None = None,
) -> dict[str, Any]:
    """Evaluate variable tracking and modular addition across hop depths."""
    results: dict[str, Any] = {
        "variable_tracking": {},
        "modular_addition": {},
    }

    generators = {
        "variable_tracking": generate_variable_tracking_examples,
        "modular_addition": generate_modular_addition_examples,
    }

    for task_name, gen_fn in generators.items():
        correct_total = 0
        count_total = 0
        for depth in depths:
            examples = gen_fn(depth=depth, num_samples=samples_per_depth, seed=seed)
            correct = 0
            for idx, ex in enumerate(
                tqdm(examples, desc=f"{task_name} d={depth}", leave=False, disable=len(examples) < 2)
            ):
                pred_idx, scores = score_choices(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=ex.prompt,
                    choices=DIGIT_CHOICES,
                    device=device,
                    length_normalize=False,
                )
                pred_digit = DIGIT_CHOICES[pred_idx]
                is_correct = pred_digit == ex.answer
                if is_correct:
                    correct += 1
                if tracer is not None:
                    tracer.log(
                        f"synthetic_{task_name}",
                        {
                            "index": idx,
                            "depth": depth,
                            "prompt": ex.prompt,
                            "gold": ex.answer,
                            "pred": pred_digit,
                            "correct": is_correct,
                            "digit_scores": {
                                d: round(s, 4) for d, s in zip(DIGIT_CHOICES, scores)
                            },
                        },
                    )
            acc = correct / len(examples)
            results[task_name][f"depth_{depth}"] = {
                "accuracy": round(acc, 4),
                "correct": correct,
                "total": len(examples),
            }
            correct_total += correct
            count_total += len(examples)

        results[task_name]["overall_accuracy"] = round(correct_total / max(count_total, 1), 4)

    return results
