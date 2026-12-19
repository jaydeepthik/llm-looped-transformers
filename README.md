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

Results and per-example JSONL traces are saved per model under `results/<model_slug>/<version>/` (for example `results/Qwen__Qwen3-0.6B/v0/qwen3_0.6b_mac_v0.json` and `traces/qwen3_0.6b_mac_v0.jsonl`) for direct comparison across versions (`v0`–`v4`).

### Run `v1` Zero-Shot Looped Transformer Sweeps
```bash
# Exact 12+4+12 split (T=1 matches v0; T=2..4 repeat middle layers 12..15)
uv run python scripts/run_looped_v1.py --config configs/qwen3_0.6b_v1_exact_mac.yaml

# Compressed 4+4+4 split (averages middle 20 layers into 4 shared core layers)
uv run python scripts/run_looped_v1.py --config configs/qwen3_0.6b_v1_compressed_mac.yaml

# Google Colab (Qwen/Qwen3-0.6B; see also notebooks/colab_v1_looped.ipynb)
uv run python scripts/run_looped_v1.py --config configs/qwen3_0.6b_v1_exact_colab.yaml
uv run python scripts/run_looped_v1.py --config configs/qwen3_0.6b_v1_compressed_colab.yaml
```

## Results Log (Mac M3 16 GB, MPS `float16`)

### `Qwen/Qwen3-0.6B` — `v0` Baseline vs. `v1` Exact Partition (`12 + 4 + 12`, `middle_slice`)
Eval settings aligned across `v0` and `v1`: WikiText-2 (`63` chunks × `512` tokens), ARC-Challenge (`100` samples), Synthetic (`50`/depth across `[1, 2, 4, 6]`), Bench (`prompt_len=128`, `gen_len=64`, `timed_runs=3`).

| Run | Eff. Depth | WikiText-2 PPL ↓ | ARC-C (100) ↑ | VarTrack Overall (`d1/d2/d4/d6`) | ModAdd Overall (`d1/d2/d4/d6`) | Decode tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0` Baseline (`use_cache=True`) | 28 | **28.81** | 34.0% | **37.5%** (`84/36/20/10`) | **33.0%** (`70/38/8/16`) | **48.65** |
| `v1` `T=1` (`use_cache=False`) | 28 | **28.81** | 34.0% | **37.5%** (`84/36/20/10`) | **33.0%** (`70/38/8/16`) | 8.58 |
| `v1` `T=2` (`use_cache=False`) | 32 | 33.42 | **35.0%** | 36.0% (`68/32/30/14`) | 13.0% (`26/12/4/10`) | 6.93 |
| `v1` `T=3` (`use_cache=False`) | 36 | 44.87 | 33.0% | 32.5% (`48/28/40/14`) | 9.0% (`12/2/14/8`) | 6.38 |
| `v1` `T=4` (`use_cache=False`) | 40 | 72.01 | 28.0% | 24.5% (`36/28/18/16`) | 10.0% (`8/12/14/6`) | 5.64 |

- **Exactness verified:** `v1` at `T=1` reproduces `v0` identically across WikiText-2 (`28.8126`, NLL `3.3608`), ARC-Challenge (`34%`), `variable_tracking` (`37.5%`), and `modular_addition` (`33.0%`).
- **Zero-shot looping signal:** Without training, repeating middle layers `12..15` doubled `variable_tracking` at `depth_4` (`20% → 40%` at `T=3`) and nudged ARC-C up to `35%` at `T=2`, while pushing hidden-state norms up ~6–8% per loop (`~220 → ~288`) and degrading WikiText-2 PPL (`28.81 → 72.01`) and `modular_addition` (`33% → 10%`).
- **KV cache cost:** Removing KV cache drops `T=1` decode throughput from `48.65 tok/s` to `8.58 tok/s` (~5.7× slower), motivating `v3` loop-indexed KV caching.
- **GSM8K (`v0` baseline, `50` samples, `enable_thinking=False`):** `52.0%` (`26/50`).

### `Qwen/Qwen3-0.6B` — `v1` Compressed (`4 + 4 + 4`, `average_buckets`, zero-shot)
Unique params drop **`596.05M → 344.35M`** (**-42.2%**, `1,136.9 MB → 656.8 MB` weights). Same aligned eval settings as above.

| `T` | Eff. Depth | WikiText-2 PPL ↓ | ARC-C (100) ↑ | VarTrack Overall | ModAdd Overall | Decode tok/s | Time |
| :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | 12 | 155,706 (`nll=11.96`) | 28.0% | 10.0% | 11.0% | 15.19 | 1m 56s |
| `2` | 16 | 204,880 (`nll=12.23`) | 27.0% | 10.0% | 7.0% | 12.38 | 2m 17s |
| `3` | 20 | 497,458 (`nll=13.12`) | 26.0% | 13.5% | 9.5% | 9.60 | 3m 0s |
| `4` | 24 | `NaN` (`fp16` overflow) | 23.0% | 11.0% | 12.0% | 6.75 | 4m 7s |
| `5` | 28 | 3,906,608 (`nll=15.18`) | 19.0% | 10.5% | 10.0% | 5.75 | 5m 16s |
| `6` | 32 | 7,262,484 (`nll=15.80`) | 17.0% | 11.5% | 8.0% | 5.02 | 5m 41s |

- **Takeaway for `v2`:** Naive cross-layer weight averaging (`average_buckets`) collapses to random guessing zero-shot (`~10%` synthetic, `PPL > 155K`, `NaN` at `T=4` in `fp16`). Starting `v2` uptraining from **`middle_slice`** preserves coherent pretrained circuits and avoids starting from `NLL ≈ 12`.
