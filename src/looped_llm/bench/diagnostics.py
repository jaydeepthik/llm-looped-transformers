"""Zero-shot loop dynamics diagnostics and Logit Lens (`v1`).

Measures how hidden states evolve across recurrent core iterations t = 0..T:
- L2 norm ||h_t|| (spots explosion or collapse)
- Cosine similarity cos(h_t, h_{t-1}) (spots convergence vs. drift)
- Relative step delta ||h_t - h_{t-1}|| / ||h_{t-1}||
- Logit Lens entropy and top-k predictions at the last token after each loop
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from looped_llm.modeling.looped import LoopedCausalLM


@torch.inference_mode()
def analyze_loop_states(
    model: LoopedCausalLM,
    loop_states: list[torch.Tensor],
    tokenizer: PreTrainedTokenizerBase | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Compute norm, drift, entropy, and Logit Lens predictions per loop step."""
    stats: list[dict[str, Any]] = []
    eps = 1e-8

    for t, h_t in enumerate(loop_states):
        h_f = h_t.float()
        mean_norm = float(h_f.norm(dim=-1).mean().item())

        entry: dict[str, Any] = {
            "step": t,
            "label": "prelude" if t == 0 else f"loop_{t}",
            "mean_hidden_norm": round(mean_norm, 4),
        }

        if t > 0:
            prev_f = loop_states[t - 1].float()
            cos = F.cosine_similarity(h_f, prev_f, dim=-1).mean().item()
            rel_delta = (
                (h_f - prev_f).norm(dim=-1) / (prev_f.norm(dim=-1) + eps)
            ).mean().item()
            entry["cosine_sim_prev"] = round(float(cos), 4)
            entry["rel_delta_prev"] = round(float(rel_delta), 4)

        # Logit Lens: project intermediate state h_t through norm + lm_head (skipping coda)
        last_h = h_t[:, -1:, :]
        logits = model.lm_head(model.norm(last_h))[0, 0, :].float()
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = float(-(probs * log_probs).sum().item())
        entry["last_token_entropy"] = round(entropy, 4)

        k = min(top_k, probs.numel())
        top_probs, top_ids = torch.topk(probs, k=k)
        top_preds: list[dict[str, Any]] = []
        for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
            item: dict[str, Any] = {"token_id": int(tid), "prob": round(float(p), 4)}
            if tokenizer is not None:
                item["token"] = tokenizer.decode([int(tid)])
            top_preds.append(item)
        entry["top_k"] = top_preds

        stats.append(entry)

    return stats


@torch.inference_mode()
def run_loop_diagnostics_on_prompt(
    model: LoopedCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    device: torch.device,
    num_loops: int = 4,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run a single prompt through `model` for `num_loops` and return diagnostics."""
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    out = model(input_ids=input_ids, num_loops=num_loops, return_loop_states=True)
    assert out.loop_states is not None
    return {
        "prompt": prompt,
        "num_loops": num_loops,
        "steps": analyze_loop_states(
            model=model,
            loop_states=out.loop_states,
            tokenizer=tokenizer,
            top_k=top_k,
        ),
    }
