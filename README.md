# Looped Transformers (`llm-looped-transformers`)

A versioned, hands-on implementation of **Looped Transformers** (depth-recurrent LLMs) built by upcycling small Hugging Face models (`HuggingFaceTB/SmolLM2-135M` for fast debugging and `Qwen/Qwen3-0.6B` as the primary target), designed to run on both **Mac M3 (16 GB, MPS)** and **Google Colab (T4 / L4 / A100)**.

See [PLAN.md](PLAN.md) for the full versioned roadmap (`v0` → `v4`).

## Quickstart (`uv`)

```bash
cd llm-looped-transformers
uv sync --extra dev
```

### Run Offline Unit Tests
```bash
uv run pytest
```

### Run `v0` Baseline Benchmarks
Fast sandbox (`SmolLM2-135M`, Mac M3):
```bash
uv run python scripts/run_baseline.py --config configs/smollm2_135m_mac.yaml
```

Primary model (`Qwen/Qwen3-0.6B`, Mac M3):
```bash
uv run python scripts/run_baseline.py --config configs/qwen3_0.6b_mac.yaml
```

Google Colab (`Qwen/Qwen3-0.6B`):
```bash
uv run python scripts/run_baseline.py --config configs/qwen3_0.6b_colab.yaml
```

Results are saved as JSON under `results/v0/` for direct comparison with upcoming looped versions (`v1`–`v4`).
