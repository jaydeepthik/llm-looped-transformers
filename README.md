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

### `v1` Loop Diagnostics & Logit Lens (`exact` vs. `compressed`)
Computed via `src/looped_llm/bench/diagnostics.py` (skipping `coda` when decoding `lm_head(norm(h_t))` at the last token).

**Prompt 1 — Variable Tracking** (`v0 = 7; v1 = v0; v2 = v1. What is v2? Answer: `, gold = `"7"`)

| Step | `exact` Norm | `exact` Cos | `exact` RelΔ | `exact` Ent | `exact` Top-1 | `comp` Norm | `comp` Cos | `comp` RelΔ | `comp` Ent | `comp` Top-1 |
| :--- | :-: | :-: | :-: | :-: | :--- | :-: | :-: | :-: | :-: | :--- |
| `prelude` | 222.2 | — | — | 6.80 | `"imate"` (0.04) | 194.2 | — | — | 6.88 | `"exion"` (0.09) |
| `loop_1` | 236.0 | **0.844** | **0.714** | 4.84 | `"ship"` (0.37) | 203.8 | **0.642** | **1.309** | 6.61 | `"ives"` (0.08) |
| `loop_2` | 251.7 | 0.958 | 0.428 | 6.20 | `"0"` (0.08) | 215.3 | 0.888 | 0.748 | 6.29 | `" Sob"` (0.14) |
| `loop_3` | 268.4 | 0.976 | 0.331 | 4.63 | `"0"` (0.25) | 228.8 | 0.951 | 0.527 | 5.65 | `" Sob"` (0.28) |
| `loop_4` | 286.6 | 0.982 | 0.289 | 4.61 | `"0"` (0.20) | 244.3 | 0.972 | 0.412 | 6.51 | `" Sob"` (0.11) |
| `loop_5` | — | — | — | — | — | 261.4 | 0.983 | 0.336 | 6.70 | `" implementation"` (0.05) |
| `loop_6` | — | — | — | — | — | 280.0 | 0.988 | 0.281 | 6.64 | `"습"` (0.06) |

**Prompt 2 — Modular Addition** (`(4 + 8 + 5) mod 10 Answer: `, gold = `"7"`)

| Step | `exact` Norm | `exact` Cos | `exact` RelΔ | `exact` Ent | `exact` Top-1 | `comp` Norm | `comp` Cos | `comp` RelΔ | `comp` Ent | `comp` Top-1 |
| :--- | :-: | :-: | :-: | :-: | :--- | :-: | :-: | :-: | :-: | :--- |
| `prelude` | 218.9 | — | — | 7.72 | `"able"` (0.10) | 191.4 | — | — | 7.61 | `"exion"` (0.03) |
| `loop_1` | 233.0 | **0.831** | **0.737** | 7.24 | `<\|endoftext\|>` (0.05) | 200.4 | **0.680** | **1.188** | 6.69 | `"termination"` (0.12) |
| `loop_2` | 249.5 | 0.958 | 0.435 | 6.52 | `"ones"` (0.15) | 210.8 | 0.888 | 0.715 | 6.26 | `"termination"` (0.12) |
| `loop_3` | 268.3 | 0.976 | 0.351 | 6.33 | `"3"` (0.11) | 223.9 | 0.950 | 0.529 | 6.53 | `"oric"` (0.11) |
| `loop_4` | 289.9 | 0.981 | 0.312 | 6.31 | `"Tickets"` (0.08) | 239.3 | 0.973 | 0.416 | 6.73 | `" runaway"` (0.07) |
| `loop_5` | — | — | — | — | — | 256.6 | 0.982 | 0.343 | 6.28 | `" runaway"` (0.15) |
| `loop_6` | — | — | — | — | — | 275.9 | 0.988 | 0.294 | 5.88 | `" runaway"` (0.20) |

- **`loop_1` shock:** `exact` transitions smoothly (`cos = 0.844 / 0.831`, `rel_delta = 0.71 / 0.74`), while `compressed` moves >100% of the state norm in one step (`cos = 0.642 / 0.680`, `rel_delta = 1.31 / 1.19`).
- **Directional plateau, magnitude drift:** Both reach `cos ≈ 0.98–0.988`, yet `rel_delta` stays `~0.28–0.31` and `mean_hidden_norm` grows `+6–8%` per loop—directly motivating Loop Gates and norm stabilization in `v2`.
- **Logit Lens signal:** `exact` enters digit-prediction mode on Prompt 1 (`"0"`, `"6"`, `"3"`, entropy `6.80 → 4.61`), whereas `compressed` never surfaces any digit in top-5 across all 6 loops on either prompt.
- **Caveat:** Because Logit Lens skips `coda`, intermediate top-1 tokens are noisy even when the full model is accurate (e.g. `exact` `T=1` gets `84%` on `depth_1` variable tracking). The trend across `t` is the diagnostic signal.

## `v2` Architecture — Loop Stabilizers & Shared-Core LoRA

Inside each recurrent loop iteration $t \in \{1, \dots, T\}$, three lightweight stabilizers (`src/looped_llm/modeling/stabilizers.py`) wrap the shared core while LoRA adapters (`src/looped_llm/training/lora.py`) adapt only `shared_core`:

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

Color key: **Blue** = Step Embedding (`e_t`), **Amber** = Input Injection / anchor (`beta_t * h_0`), **Green** = Loop Gate (`g_t` / `alpha_t` and residual skip `h_{t-1}`), **Purple** = Shared Core + LoRA.

| Component | Where It Runs | Trainable Params (`Qwen3-0.6B`, `T_max=4`) | Init | Role |
| :--- | :--- | :---: | :--- | :--- |
| **Step Embedding (`e_t`)** | Before `shared_core` | `4 × 1024 = 4,096` | `0` | Tells weight-tied core which iteration `t` it is on |
| **Input Injection (`beta_t`)** | Before `shared_core` | `4` *(or `4,096` per-channel)* | `0` | Anchors back to Prelude output `h_0` so prompt info isn't lost |
| **Loop Gate (`g_t`)** | After `shared_core` | `4` *(or `4,096` per-channel)* | `g_1=+4`, `g_{t>1}=-2` | Controls norm drift by blending `h_core` with `h_{t-1}` |
| **LoRA (`lora_a`, `lora_b`)** | Inside `shared_core` only | `q/k/v/o/gate/up/down_proj` (rank `8`) | `B = 0`, `A = Kaiming` | Adapts recurrent core computation while keeping base weights frozen |

Notice `apply_gate` blends `h_core` back with **`h_{t-1}`** (before `e_t` and `beta_t * h_0` were added), not with `h_in`, so the step embedding and anchor don't stack onto the residual stream across iterations.
