"""Offline unit tests for v0 scaffolding, evaluation, and benchmarking."""

from __future__ import annotations

from pathlib import Path
import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from looped_llm.bench.metrics import benchmark_generation
from looped_llm.config import load_config
from looped_llm.device import resolve_device, resolve_dtype
from looped_llm.eval.perplexity import evaluate_token_chunks_perplexity
from looped_llm.eval.reasoning import extract_numeric_answer
from looped_llm.eval.scoring import score_choices
from looped_llm.eval.synthetic import (
    generate_modular_addition_examples,
    generate_variable_tracking_examples,
)
from looped_llm.loader import inspect_model_architecture
from looped_llm.traces import TraceLogger, build_run_output_dir, model_slug


class _CharTokenizer:
    """Minimal deterministic tokenizer for offline unit tests."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [2 + (ord(ch) % 60) for ch in text]
        if add_special_tokens:
            return [1] + ids
        return ids


def _build_tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def test_device_and_dtype_resolution() -> None:
    cpu = resolve_device("cpu")
    assert cpu.type == "cpu"
    assert resolve_dtype("auto", cpu) == torch.float32
    assert resolve_dtype("fp16", cpu) == torch.float16
    assert resolve_dtype("bf16", cpu) == torch.bfloat16
    assert resolve_dtype("auto", torch.device("mps")) == torch.float16
    with pytest.raises(ValueError):
        resolve_dtype("int4", cpu)


def test_yaml_configs_load_cleanly() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ["smollm2_135m_mac.yaml", "qwen3_0.6b_mac.yaml", "qwen3_0.6b_colab.yaml"]:
        cfg = load_config(root / "configs" / name)
        assert cfg.model.name
        assert cfg.model.cache_dir == "models"
        assert cfg.eval.dataset_cache_dir == ".hf_cache/datasets"
        assert cfg.bench.prompt_len > 0


def test_synthetic_generators_are_deterministic_and_valid() -> None:
    vt1 = generate_variable_tracking_examples(depth=3, num_samples=5, seed=7)
    vt2 = generate_variable_tracking_examples(depth=3, num_samples=5, seed=7)
    assert vt1 == vt2
    assert all(ex.answer in {str(d) for d in range(10)} for ex in vt1)

    ma1 = generate_modular_addition_examples(depth=4, num_samples=5, seed=11)
    assert len(ma1) == 5
    for ex in ma1:
        expr = ex.prompt.split("Expression: (")[1].split(") mod 10")[0]
        expected = sum(int(x.strip()) for x in expr.split("+")) % 10
        assert ex.answer == str(expected)


def test_extract_numeric_answer() -> None:
    assert extract_numeric_answer("Reasoning...\n#### 42") == "42"
    assert extract_numeric_answer("Final: \\boxed{1,234}") == "1234"
    assert extract_numeric_answer("The total is 7.0 apples.") == "7"
    assert extract_numeric_answer("No numbers here") is None


def test_tiny_qwen3_eval_and_benchmark_offline() -> None:
    device = torch.device("cpu")
    model = _build_tiny_qwen3().to(device)
    tok = _CharTokenizer()

    arch = inspect_model_architecture(model)
    assert arch["num_hidden_layers"] == 2
    assert arch["model_type"] == "qwen3"

    best_idx, scores = score_choices(
        model=model,
        tokenizer=tok,  # type: ignore[arg-type]
        prompt="Answer: ",
        choices=["0", "1", "2"],
        device=device,
    )
    assert 0 <= best_idx < 3
    assert len(scores) == 3

    chunks = [torch.randint(2, 60, (16,)), torch.randint(2, 60, (16,))]
    ppl = evaluate_token_chunks_perplexity(model, chunks, device)
    assert ppl["num_tokens"] == 30
    assert ppl["perplexity"] > 1.0

    bench = benchmark_generation(
        model=model,
        device=device,
        prompt_len=8,
        gen_len=4,
        warmup_runs=1,
        timed_runs=1,
        use_cache=True,
    )
    assert bench["prefill_tok_per_sec"] > 0
    assert bench["decode_tok_per_sec"] > 0


def test_per_model_output_dir_and_trace_logger(tmp_path: Path) -> None:
    assert model_slug("Qwen/Qwen3-0.6B") == "Qwen__Qwen3-0.6B"
    out_dir = build_run_output_dir(tmp_path, "Qwen/Qwen3-0.6B", version="v0")
    assert out_dir == tmp_path / "Qwen__Qwen3-0.6B" / "v0"
    assert out_dir.is_dir()

    trace_path = out_dir / "traces" / "sample.jsonl"
    with TraceLogger(trace_path, enabled=True) as tracer:
        tracer.log("gsm8k", {"index": 0, "gold": "42", "pred": "42", "correct": True})
        assert tracer.count == 1

    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["task"] == "gsm8k"
    assert rows[0]["correct"] is True
