# Looped Transformers (`llm-looped-transformers`)

A versioned, hands-on implementation of **Looped Transformers** (depth-recurrent LLMs) built by upcycling small Hugging Face models (`HuggingFaceTB/SmolLM2-135M` for fast debugging and `Qwen/Qwen3-0.6B` as the primary target), designed to run on both **Mac M3 (16 GB, MPS)** and **Google Colab (T4 / L4 / A100)**.

- **Roadmap:** [PLAN.md](PLAN.md)
- **Full results, 30-run ablations & diagnostics:** [RESULTS.md](RESULTS.md)

## High-Level Results (`Qwen/Qwen3-0.6B`, Mac M3 16 GB)

Headline snapshot across versions (`12 + 4 + 12` `middle_slice` split; aligned evals: WikiText-2 `63×512`, Synthetic `50`/depth, GSM8K `50`). Full tables including Colab L4 (`bf16`), `v1` compressed, diagnostics, and all sweeps are in **[RESULTS.md](RESULTS.md)**.

| Version | Configuration | Params Trained | WikiText PPL ↓ | VarTrack ↑ | ModAdd ↑ | GSM8K (50) ↑ | Decode `tok/s` ↑ | KV MB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0`** | Base model (KV cache on) | `0` | `28.81` | `37.5%` | `33.0%` | **`52%`** (26/50) | **`48.65`** | — |
| **`v1`** | Zero-shot looped `T=1` / `T=4` (uncached) | `0` | `28.81 → 72.01` | `37.5 → 24.5%` | `33.0 → 10.0%` | — | `8.58 → 5.64` | — |
| **`v2`** | Stabilizers + LoRA (`T=1..4`) | `725K` | **`23.8 → 23.9`** | **`98.0%`** | `63 → 62%` | — | *(uncached)* | — |
| **`v2`** | Stabilizers only, No-LoRA (`T=1..4`) | `4,104` | `26.9 → 27.1` | `77 → 85%` | **`65.5 → 62.5%`** | — | *(uncached)* | — |
| **`v3`** | LoRA + `exact` KV (`T=1 / T=4`) | `725K` | `23.84 / 23.94` | **`98.0%`** | `63 / 62%` | `36% / 38%` | `46.08 / 32.14` | `21 / 30` |
| **`v3`** | LoRA + `share_first` KV (`T=4`) | `725K` | `24.02` | `97.5%` | `61.0%` | `44%` (22/50) | `32.72` | **`21`** |
| **`v3`** | No-LoRA + `exact` KV (`T=1 → T=4`) | `4,104` | `26.86 / 27.10` | `77 → 85%` | `65.5 / 62.5%` | `42% → 48%` | `48.53 / 31.60` | `21 / 30` |
| **`v4`** | Adaptive exit (`share_first`, `thr=0.06`, `avg=2.88`) | `4,104` | — | — | — | `46%` (23/50) | `35.52`*(gsm)* | **`21`** |

*Colab L4 (`v2`, `bf16`, 300 steps, deep supervision): `lora+gate+step+anchor` reaches **PPL `20.5`**, **VarTrack `99.4%`**, **ModAdd `61.6%`** (`0` NaNs across all 30 runs).*

### Key Takeaways
1. **Naive looping drifts; `Loop Gate` fixes it.** Zero-shot `middle_slice` matches `v0` at `T=1` (`28.81`) but drifts to `72.01` by `T=4`; `average_buckets` collapses (`PPL > 155K`). Adding `LoopStabilizers` eliminates `T=1 → T=4` drift (`ΔPPL ≤ 0.1`), with `Step Embedding` (`4,096` params) driving the largest jump even on frozen weights.
2. **LoRA vs. No-LoRA trade-off:** LoRA (`725K`) wins in-distribution (`PPL 23.8`, `VarTrack 98%`, `99.4%` Colab) but overfits the WikiText + synthetic mix and hurts `GSM8K` (`38%` vs. `v0` `52%`). Frozen weights + stabilizers (`4,104` params) preserve `GSM8K` and scale monotonically (`42% → 48%` across `T=1..4`).
3. **`LoopKVCache` restores speed (`5.6×`):** `exact` matches uncached `v1`/`v2` identically (`atol=1e-5`), recovering `46.08 tok/s` at `T=1` (`32.14` at `T=4`). `share_first` cuts `T=4` KV memory by **`30%`** (`30 → 21 MB`, `~500 MB` driver RAM) with `+0.08–0.10` PPL.
4. **Adaptive Early Exit works test-time (`v4`):** On No-LoRA `share_first`, `rel_delta` threshold `0.06` mixes depths (`47.6% / 17.3% / 35.2%` across loops `2/3/4`, `avg_loops = 2.88`), ties `T=4` `GSM8K` (`46%`), runs **`+11.1%` faster**, and avoids `carry_over_core` copies (`21 MB` flat KV).

## `v2` Architecture — Loop Stabilizers & Shared-Core LoRA

Inside each recurrent loop iteration $t \in \{1, \dots, T\}$, three lightweight stabilizers (`src/looped_llm/modeling/stabilizers.py`) wrap the shared core while optional LoRA adapters (`src/looped_llm/training/lora.py`) adapt only `shared_core`:

```mermaid
flowchart TD
    X["Input IDs"] --> E["embed_tokens (frozen)"]
    E --> P["Prelude layers 0..11 (frozen)"]
    P --> H0["h_0 (saved read-only anchor)"]

    subgraph LOOP["Repeated T times (step t = 1..T)"]
        H0 -. "init (t = 1 only)" .-> PREV["h_{t-1} (current loop state)"]
        PREV --> ADD["Add stabilizers (prepare_input): h_in = h_{t-1} + e_t + beta_t * h_0"]
        SE["Step Embedding e_t (init 0)"] --> ADD
        H0 -. "Anchor residual (beta_t, init 0)" .-> ADD
        ADD --> CORE["Shared Core layers 12..15 (frozen base + LoRA A, B)"]
        CORE --> HC["h_core"]
        HC --> GATE["Loop Gate (apply_gate): h_t = alpha_t * h_core + (1 - alpha_t) * h_{t-1}"]
        PREV -. "Residual skip (1 - alpha_t)" .-> GATE
        G["alpha_t = sigmoid(g_t) (g_1=+4.0, g_{t>1}=-2.0)"] --> GATE
        GATE --> HT["h_t (updated loop state)"]
        HT -. "loop back (if t < T)" .-> PREV
    end

    HT -. "exit (when t = T)" .-> C["Coda layers 16..27 (frozen)"]
    C --> N["RMSNorm + lm_head (frozen)"]
    N --> O["Logits"]

    classDef stepStyle fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef anchorStyle fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef gateStyle fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef coreStyle fill:#f3e8ff,stroke:#7c3aed,stroke-width:2px,color:#4c1d95

    class SE stepStyle
    class H0 anchorStyle
    class G,GATE gateStyle
    class CORE coreStyle

    linkStyle 5 stroke:#2563eb,stroke-width:3px
    linkStyle 6 stroke:#d97706,stroke-width:3px
    linkStyle 10 stroke:#16a34a,stroke-width:3px
    linkStyle 11 stroke:#16a34a,stroke-width:3px
```

Color key: **Blue** = Step Embedding (`e_t`, `4,096` params), **Amber** = Input Injection / anchor (`beta_t * h_0`, `4` params), **Green** = Loop Gate (`g_t` / `alpha_t`, `4` params, blends back with `h_{t-1}` so `e_t` and `h_0` don't stack), **Purple** = Shared Core + optional LoRA (`rank=8`, `721K` params).

## Quickstart (`uv`)

```bash
cd llm-looped-transformers
uv sync --extra dev
uv run pytest -v   # offline unit tests (v0..v4)
```

| Version | Mac M3 Command | Colab Notebook |
| :--- | :--- | :--- |
| **`v0` Baseline** | `uv run python scripts/run_baseline.py --config configs/qwen3_0.6b_mac.yaml` | `notebooks/colab_v0_baseline.ipynb` |
| **`v1` Zero-Shot Loop** | `uv run python scripts/run_looped_v1.py --config configs/qwen3_0.6b_v1_exact_mac.yaml` | `notebooks/colab_v1_looped.ipynb` |
| **`v2` Uptrain + Ablations** | `uv run python scripts/run_uptrain_v2.py --config configs/qwen3_0.6b_v2_mac.yaml` | `notebooks/colab_v2_uptrain.ipynb` |
| **`v3` KV Cache Bench** | `uv run python scripts/run_kv_bench_v3.py --config configs/qwen3_0.6b_v3_mac.yaml` | `notebooks/colab_v3_kv_cache.ipynb` |
| **`v4` Adaptive Early Exit** | `uv run python scripts/run_adaptive_v4.py --config configs/qwen3_0.6b_v4_mac.yaml` | `notebooks/colab_v4_adaptive.ipynb` |

Results and per-example JSONL traces are saved per model under `results/<model_slug>/<version>/`. All Hugging Face downloads are stored locally under `./models/` and `./.hf_cache/`.

## Repository Layout

- `src/looped_llm/modeling/` — `LoopedCausalLM`, `LoopStabilizers`, `LoopKVCache` (`exact` / `share_first` / carry-over), `early_exit`, checkpoints
- `src/looped_llm/training/` — pure-PyTorch `LoRALinear`, disjoint WikiText + synthetic data builder, uptraining loop
- `src/looped_llm/eval/` — WikiText-2 PPL, ARC-Challenge, GSM8K, synthetic `VarTrack` & `ModAdd`
- `src/looped_llm/bench/` — prefill/decode latency & memory benchmarks, Logit Lens & drift diagnostics
- `scripts/` — CLI entrypoints for `v0`–`v4` and `v2` ablation runner
- `configs/` & `notebooks/` — Mac M3 & Google Colab configs and runner notebooks
- `tests/` — offline equivalence and invariant tests (`test_v0_core.py` through `test_v4_early_exit.py`)
