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

Results and per-example JSONL traces are saved per model under `results/<model_slug>/v0/` (for example `results/Qwen__Qwen3-0.6B/v0/qwen3_0.6b_mac_v0.json` and `traces/qwen3_0.6b_mac_v0.jsonl`) for direct comparison with upcoming looped versions (`v1`–`v4`).
