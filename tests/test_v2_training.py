"""Offline unit tests for v2 LoRA, disjoint training data, and uptraining loop."""

from __future__ import annotations

import torch
import torch.nn as nn

from looped_llm.modeling import LoopedCausalLM, LoopedConfig, StabilizerConfig
from looped_llm.training import (
    LoRALinear,
    UptrainConfig,
    UptrainDataset,
    build_synthetic_train_samples,
    collate_uptrain_batch,
    extract_lora_state_dict,
    uptrain_looped_model,
)
from looped_llm.training.data import IGNORE_INDEX, TokenSample


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [2 + (ord(ch) % 60) for ch in text]
        return ([1] + ids) if add_special_tokens else ids


def _tiny_qwen3(num_layers: int = 6):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    return Qwen3ForCausalLM(cfg)


def test_lora_linear_zero_init_and_frozen_base() -> None:
    base = nn.Linear(16, 12, bias=False)
    lora = LoRALinear(base, rank=4, alpha=8.0)

    assert not base.weight.requires_grad
    assert lora.lora_a.requires_grad
    assert lora.lora_b.requires_grad

    x = torch.randn(2, 5, 16)
    assert torch.allclose(base(x), lora(x), atol=1e-6)


def test_synthetic_train_samples_mask_prompt_and_collate() -> None:
    tok = _CharTokenizer()
    samples = build_synthetic_train_samples(
        tokenizer=tok,  # type: ignore[arg-type]
        depths=[1, 2],
        samples_per_depth=3,
        seed=100_042,
        max_seq_len=256,
    )
    assert len(samples) == 12  # 2 tasks * 2 depths * 3
    for s in samples:
        assert s.source == "synthetic"
        assert s.labels[0] == IGNORE_INDEX
        assert s.labels[-1] != IGNORE_INDEX

    batch = collate_uptrain_batch(samples[:4], pad_token_id=0)
    assert batch["input_ids"].shape == batch["attention_mask"].shape == batch["labels"].shape


def test_uptrain_updates_only_lora_and_stabilizers() -> None:
    base = _tiny_qwen3(num_layers=6)
    looped = LoopedCausalLM.from_pretrained_model(
        base,
        LoopedConfig(prelude_layers=2, core_layers=2, coda_layers=2, num_loops=1),
        copy_weights=True,
        stabilizer_config=StabilizerConfig(max_loops=3),
    )
    frozen_before = looped.prelude[0].self_attn.q_proj.weight.detach().clone()
    core_base_before = looped.shared_core[0].self_attn.q_proj.weight.detach().clone()

    samples = [
        TokenSample(input_ids=[1, 5, 6, 7, 8, 9], labels=[1, 5, 6, 7, 8, 9], source="lm")
        for _ in range(4)
    ]
    ds = UptrainDataset(samples, seed=7)

    summary = uptrain_looped_model(
        model=looped,
        dataset=ds,
        pad_token_id=0,
        device=torch.device("cpu"),
        train_cfg=UptrainConfig(
            sample_loops=[1, 2, 3],
            lora_rank=4,
            batch_size=2,
            grad_accum_steps=1,
            max_steps=3,
            use_deep_supervision=True,
            log_every=1,
        ),
        seed=7,
    )
    assert len(summary["history"]) == 3
    assert summary["lora_trainable_params"] > 0
    assert summary["stabilizer_trainable_params"] > 0
    assert len(extract_lora_state_dict(looped.shared_core)) > 0

    # Frozen prelude and wrapped core base weights must remain unchanged
    assert torch.equal(looped.prelude[0].self_attn.q_proj.weight, frozen_before)
    assert torch.equal(looped.shared_core[0].self_attn.q_proj.base_layer.weight, core_base_before)
