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

## `v2` Ablation Results (30 Runs: 15 Mac M3 + 15 Colab L4)

All 30 runs completed with **`skipped_nonfinite: 0`** using `Qwen/Qwen3-0.6B` (`12 + 4 + 12`, `middle_slice`, `random-T` sampling from `[1, 2, 3, 4]`).

### Mac M3 (`fp16`, 120 steps, `deep_supervision=False`)
Aligned with Mac `v0`/`v1`: WikiText-2 (`63` chunks × `512`), ARC-C (`100` samples), Synthetic (`50`/depth across `[1, 2, 4, 6]`).

| Run | Params | `PPL` (`1 / 2 / 3 / 4`) ↓ | `ARC-C` (`1/2/3/4`) ↑ | `VarTrack` (`1/2/3/4`) ↑ | `ModAdd` (`1/2/3/4`) ↑ | Train |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0` / `v1` baseline | `0` | `28.8 / 33.4 / 44.9 / 72.0` | `34 / 35 / 33 / 28%` | `37.5 / 36.0 / 32.5 / 24.5%` | `33.0 / 13.0 / 9.0 / 10.0%` | — |
| `anchor` | `4` | `28.7 / 32.1 / 38.6 / 48.8` | `34 / 36 / 34 / 33%` | `37.5 / 40.0 / 35.5 / 34.5%` | `28.0 / 7.0 / 9.5 / 10.0%` | 5m 43s |
| `gate` | `4` | `28.7 / 28.9 / 29.2 / 29.6` | `35 / 35 / 34 / 34%` | `38.0 / 37.0 / 37.0 / 37.5%` | `32.0 / 33.0 / 30.5 / 23.5%` | 6m 37s |
| `gate + anchor` | `8` | `28.7 / 28.8 / 29.1 / 29.5` | `34 / 35 / 36 / 35%` | `38.0 / 37.5 / 37.0 / 37.5%` | `34.0 / 32.5 / 29.0 / 24.0%` | 6m 36s |
| `step` | `4,096` | `26.6 / 28.1 / 33.0 / 43.2` | **`40`**`/ 34 / 29 / 33%` | `69.5 / 84.0 / 86.5 / 79.0%` | `55.5 / 53.0 / 43.0 / 27.5%` | 7m 1s |
| `step + anchor` | `4,100` | `26.6 / 27.7 / 31.2 / 37.1` | `39 / 35 / 34 / 31%` | `68.5 / 84.5 / 87.5 / 83.5%` | `53.5 / 48.0 / 42.0 / 32.0%` | 6m 33s |
| `gate + step` | `4,100` | `26.8 / 26.8 / 26.9 / 27.1` | `38 / 38 / 37 / 36%` | `76.0 / 78.5 / 83.0 / 84.5%` | `62.0 / 61.5 / 61.0 / 60.5%` | 5m 54s |
| `gate + step + anchor` | `4,104` | `26.9 / 26.8 / 26.9 / 27.1` | `37 / 39 / 38 / 38%` | `77.0 / 82.0 / 84.5 / 85.0%` | **`65.5`**`/ 64.5 / 64.5 / 62.5%` | 7m 13s |
| `lora` | `721K` | `24.3 / 25.2 / 29.2 / 36.7` | `39 / 33 / 29 / 24%` | `96.5 / 96.5 / 91.0 / 85.5%` | `57.0 / 53.5 / 48.0 / 35.5%` | 2m 56s |
| `lora + anchor` | `721K` | `24.3 / 24.8 / 27.6 / 32.4` | `38 / 35 / 33 / 28%` | `95.5 / 96.5 / 94.0 / 90.5%` | `58.0 / 50.5 / 49.0 / 40.5%` | 4m 29s |
| `lora + gate` | `721K` | `24.1 / 24.0 / 24.0 / 24.1` | `38 / 38 / 35 / 36%` | `98.5 / 98.0 / 98.0 / 98.0%` | `62.5 / 60.5 / 59.5 / 60.0%` | 4m 25s |
| `lora + gate + anchor` | `721K` | `24.1 / 24.0 / 24.0 / 24.1` | `39 / 38 / 36 / 36%` | `98.0 / 98.5 / 98.0 / 98.0%` | `62.0 / 61.5 / 61.0 / 59.0%` | 4m 8s |
| `lora + step` | `725K` | `24.1 / 24.9 / 28.5 / 35.1` | `37 / 35 / 31 / 23%` | `96.0 / 94.0 / 91.5 / 88.0%` | `58.0 / 48.5 / 47.0 / 30.5%` | 4m 21s |
| `lora + step + anchor` | `725K` | `24.1 / 24.6 / 27.1 / 31.4` | `38 / 35 / 34 / 30%` | `96.0 / 97.0 / 94.5 / 91.5%` | `57.5 / 49.5 / 46.5 / 40.5%` | 4m 7s |
| `lora + gate + step` | `725K` | **`23.8 / 23.8 / 23.8 / 23.9`** | `38 / 38 / 36 / 38%` | `98.0 / 97.5 / 97.5 / 98.0%` | `62.5 / 60.0 / 59.5 / 58.5%` | 3m 58s |
| **`lora + gate + step + anchor`** | **`725K`** | **`23.8 / 23.8 / 23.8 / 23.9`** | `37 / 36 / 38 / 38%` | **`98.0 / 98.0 / 98.0 / 98.0%`** | `63.0 / 62.0 / 62.0 /` **`62.0%`** | 3m 42s |

### Colab L4 (`bf16`, 300 steps, `deep_supervision=True`)
Aligned with Colab `v0`/`v1`: WikiText-2 (`111` chunks × `512`), ARC-C (`250` samples), Synthetic (`100`/depth across `[1, 2, 4, 6, 8]`).

| Run | Params | `PPL` (`1 / 2 / 3 / 4`) ↓ | `ARC-C` (`1/2/3/4`) ↑ | `VarTrack` (`1/2/3/4`) ↑ | `ModAdd` (`1/2/3/4`) ↑ | Train |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `anchor` | `4` | `29.7 / 33.4 / 40.3 / 50.9` | `32.8 / 32.8 / 29.6 / 27.2%` | `34.4 / 37.8 / 34.4 / 33.6%` | `26.0 / 10.0 / 11.4 / 11.6%` | 5m 2s |
| `gate` | `4` | `29.7 / 29.9 / 30.1 / 30.3` | `31.6 / 32.0 / 32.4 / 32.4%` | `34.4 / 34.0 / 34.8 / 34.8%` | `28.4 / 28.6 / 26.4 / 24.8%` | 4m 51s |
| `gate + anchor` | `8` | `29.6 / 29.7 / 29.9 / 30.1` | `32.4 / 32.8 / 33.2 / 32.8%` | `35.0 / 34.8 / 34.6 / 34.8%` | `27.4 / 27.4 / 26.6 / 23.4%` | 5m 4s |
| `step` | `4,096` | `25.6 / 26.6 / 30.1 / 36.1` | `36.0 / 36.4 / 30.8 / 28.0%` | `87.4 / 94.8 / 92.2 / 88.6%` | `53.2 / 54.0 / 49.0 / 40.6%` | 5m 3s |
| `step + anchor` | `4,100` | `25.5 / 26.3 / 28.6 / 32.0` | `35.2 / 36.0 / 33.6 / 30.4%` | `88.8 / 94.4 / 94.0 / 91.8%` | `53.2 / 53.4 / 47.6 / 41.8%` | 5m 3s |
| `gate + step` | `4,100` | `25.5 / 25.4 / 25.5 / 25.6` | `34.8 / 34.8 / 34.8 / 34.4%` | `90.8 / 92.4 / 92.6 / 93.0%` | `53.2 / 53.0 / 53.6 / 53.0%` | 5m 7s |
| `gate + step + anchor` | `4,104` | `25.5 / 25.4 / 25.5 / 25.5` | `34.8 / 34.8 / 34.4 / 36.0%` | `91.0 / 92.0 / 92.2 / 91.8%` | `52.4 / 52.8 / 53.0 / 51.8%` | 5m 5s |
| `lora` | `721K` | `21.1 / 21.2 / 23.1 / 26.5` | `34.8 / 32.8 / 30.4 / 29.2%` | `99.6 / 99.8 / 99.4 / 97.8%` | `59.2 / 61.6 / 56.2 / 50.4%` | 5m 34s |
| `lora + anchor` | `721K` | `20.9 / 21.0 / 22.4 / 24.6` | `36.0 / 34.0 / 30.8 / 29.6%` | `99.8 / 99.8 /` **`100.0`** `/ 99.8%` | `56.6 / 58.2 / 57.2 / 53.2%` | 5m 34s |
| `lora + gate` | `721K` | `20.6 / 20.5 / 20.6 / 20.6` | `36.4 / 36.0 / 36.0 /` **`36.8%`** | `99.4 / 99.4 / 99.4 / 99.4%` | `59.4 / 60.0 / 60.0 / 59.6%` | 5m 35s |
| `lora + gate + anchor` | `721K` | `20.6 / 20.5 / 20.5 / 20.6` | **`37.2`** `/ 36.8 / 36.4 / 36.4%` | `99.4 / 99.4 / 99.4 / 99.4%` | `57.2 / 58.2 / 58.6 / 58.4%` | 5m 39s |
| `lora + step` | `725K` | `20.9 / 21.1 / 22.8 / 25.7` | `35.2 / 34.0 / 30.4 / 29.2%` | `98.8 / 99.6 / 99.4 / 98.2%` | `57.8 / 56.6 / 51.0 / 41.0%` | 5m 35s |
| `lora + step + anchor` | `725K` | `20.8 / 20.9 / 22.2 / 24.0` | `35.2 / 34.0 / 31.2 / 29.2%` | `99.8 /` **`100.0 / 100.0`** `/ 99.8%` | `60.6 / 58.0 / 55.0 / 54.4%` | 5m 36s |
| `lora + gate + step` | `725K` | **`20.5 / 20.5 / 20.5 / 20.6`** | `36.0 / 36.0 / 36.4 / 34.8%` | `99.4 / 99.4 / 99.4 / 99.4%` | `61.2 / 61.2 / 61.0 /` **`61.2%`** | 5m 35s |
| **`lora + gate + step + anchor`** | **`725K`** | **`20.5 / 20.5 / 20.5 / 20.5`** | `36.4 / 34.4 / 35.2 / 34.4%` | **`99.4 / 99.4 / 99.4 / 99.4%`** | **`61.4 / 61.6`** `/ 61.0 / 60.4%` | 5m 35s |

### Key Takeaways from `v2`
- **`Loop Gate` eliminates `T=1 → T=4` drift in every pairing** (`ΔPPL ≤ 0.1`), vs. sharp drift on every un-gated run (even with LoRA + deep supervision).
- **Gate trade-off:** Scalar `gate_alphas` tighten to `~0.08` on loops `3–4` on Colab (`rel_delta = 0.037`, `cos = 0.9997`), giving best stability (`PPL 20.5`), while un-gated `lora + step + anchor` keeps `rel_delta = 0.235` and hits **`100.0%` (`500/500`)** on `VarTrack` at `T=2, 3` (at the cost of `PPL@4 = 24.0`).
- **`Step Embedding` (`4,096` params) drives huge gains even with a frozen backbone** (`VarTrack 37.5% → 87.5%` Mac / `94.8%` Colab; `ModAdd 33% → 65.5%` Mac; `PPL 28.8 → 26.6` Mac / `25.5` Colab).
- **`Input Injection / Anchor` (`4` params)** cuts `T=4` drift on every un-gated run and gives small additive boosts on `ModAdd@4` and `VarTrack`.
  - **Direction vs. magnitude nuance:** Because `prepare_input` adds `anchor_scale[t] * h_0` *additively* (`h_{t-1} + beta_t * h_0`, no norm inside `prepare_input`), positive `anchor_scales` actually **inflate** the raw L2 norm when used without `loop_gate` (`222.2 → 479.3` in `v2_ablation_anchor`, vs. `222.2 → 286.6` in `v1`). However, `RMSNorm` inside each `Qwen3DecoderLayer` and before `lm_head` divides out overall scale—so `anchor` helps by pulling the vector's **direction** back toward `h_0` (`cos4: 0.982 → 0.994`, `PPL@4: 72.0 → 48.8`). `loop_gate` is what controls **both** magnitude and direction (`norm: 222 → 227–242`, `cos4: 0.999–1.000`). *(To anchor direction without inflating norm, use a convex blend `(1 - γ) * h_{t-1} + γ * h_0`.)*
  - Note: `diagnostics.py` measures `mean_hidden_norm` at `step 0` (`prelude`) *before* `prepare_input`, and at `step 1..T` *after* `prepare_input → shared_core → apply_gate`.
- **Overall winner:** `lora + gate + step + anchor` (`725K` params) — balanced best across both Mac and Colab. `ModAdd` still plateaus past `depth_5` (`~60–62%`); follow-up leads for `v4`/`v2.1` are `per_channel_gate: true` and per-sample balanced loss.

## `v3` — Loop-Indexed KV Cache & Inference Benchmarks

`src/looped_llm/modeling/kv_cache.py` introduces `LoopKVCache`, keyed by `(section, layer_idx, loop_step)`, supporting:
- **`exact`:** independent KV buffer per core loop (`p + T × m + c` slots) — mathematically identical to uncached `v1`/`v2` (`atol=1e-5` verified in `tests/test_v3_kv_cache.py`).
- **`share_first`:** caches core `(K, V)` on loop `t=1` and reuses a read-only view on loops `t=2..T` (`p + m + c` slots, `T×` less core KV memory).

### Run `v3` Benchmarks
```bash
# Mac M3 (loads winning v2 checkpoint + benchmarks uncached vs exact vs share_first + GSM8K)
uv run python scripts/run_kv_bench_v3.py --config configs/qwen3_0.6b_v3_mac.yaml

# Google Colab (see also notebooks/colab_v3_kv_cache.ipynb)
uv run python scripts/run_kv_bench_v3.py --config configs/qwen3_0.6b_v3_colab.yaml
```

### Mac M3 Results (`v2_ablation_lora_gate_step_anchor.pt`, MPS `float16`, `prompt=128`, `gen=64`)
Aligned with Mac `v0`–`v2`: WikiText-2 (`63` chunks × `512`), Synthetic (`50`/depth across `[1, 2, 4, 6]`), GSM8K (`50` samples, `max_new_tokens=256`).

| `T` | Mode | Decode `tok/s` ↑ | Speedup | Slots | KV MB | Driver MB | PPL ↓ | VarTrk ↑ | ModAdd ↑ | GSM8K (50) ↑ |
| :-: | :--- | :---: | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `1` | `uncached` | `8.15` | `1.0×` | — | — | `3,805` | — | — | — | — |
| `1` | `exact` | **`46.08`** | **`5.65×`** | `28` | `21.0` | `3,372` | `23.84` | `98.0%` | `63.0%` | `36.0%` (18/50) |
| `1` | `share_first` | `45.60` | `5.60×` | `28` | `21.0` | `3,372` | `23.84` | `98.0%` | `63.0%` | `36.0%` (18/50) |
| `2` | `uncached` | `7.43` | `1.0×` | — | — | `3,822` | — | — | — | — |
| `2` | `exact` | `40.54` | **`5.46×`** | `32` | `24.0` | `3,534` | **`23.79`** | `98.0%` | `62.0%` | **`42.0%`** (21/50) |
| `2` | `share_first` | **`41.03`** | **`5.52×`** | **`28`** | **`21.0`** | **`3,374`** | `23.82` | `98.0%` | `61.5%` | `38.0%` (19/50) |
| `3` | `uncached` | `6.65` | `1.0×` | — | — | `3,830` | — | — | — | — |
| `3` | `exact` | `35.85` | **`5.39×`** | `36` | `27.0` | `3,702` | `23.82` | `98.0%` | `62.0%` | `40.0%` (20/50) |
| `3` | `share_first` | **`36.31`** | **`5.46×`** | **`28`** | **`21.0`** | **`3,374`** | `23.88` | `97.5%` | `61.5%` | `42.0%` (21/50) |
| `4` | `uncached` | `6.04` | `1.0×` | — | — | `3,830` | — | — | — | — |
| `4` | `exact` | `32.14` | **`5.32×`** | `40` | `30.0` | `3,870` | `23.94` | `98.0%` | `62.0%` | `38.0%` (19/50) |
| `4` | `share_first` | **`32.72`** | **`5.42×`** | **`28`** | **`21.0`** | **`3,374`** | `24.02` | `97.5%` | `61.0%` | **`44.0%`** (22/50) |

- **Speed recovery:** `exact` hits `46.08 tok/s` at `T=1` (**5.65×** vs. uncached, ~95% of native HF `v0`'s `48.65 tok/s`) and `32.14 tok/s` at `T=4` (40 effective layers), matching `v2` PPL/synthetic scores to 4 decimal places.
- **`share_first` compression:** On gated `v2` (`cos = 0.9994`, `rel_delta = 0.047`), `share_first` holds KV cache flat at `21.0 MB` (`28` slots, **`-30%` total / `4×` core KV savings**, `-496 MB` MPS driver memory at `T=4`) and runs slightly faster (`+0.5 tok/s`) with minimal quality delta (`+0.08` PPL, `-0.5%` VarTrk, `-1.0%` ModAdd at `T=4`).
- **`GSM8K` observation:** `v2` (`WikiText-2` + synthetic only, no math CoT data) starts below unmodified `v0` (`52.0% → 36.0%` at `T=1`), and extra loops recover part of the gap (`42.0%` `exact` at `T=2`, `44.0%` `share_first` at `T=4`).

### Mac M3 Results — No-LoRA Control (`v2_ablation_gate_step_anchor.pt`, `4,104` params)
Tests the hypothesis that LoRA (`725K` params) overfits the `v2` WikiText + synthetic mix and forgets math CoT on `GSM8K`. Same aligned eval settings as above (`max_steps=120` vs. LoRA's `max_steps=60`, `has_lora=false`, output: `qwen3_0.6b_v3_nolora_mac.json`).

| `T` | Mode | Decode `tok/s` ↑ | Slots | KV MB | Driver MB | PPL ↓ | VarTrk (`d6`) ↑ | ModAdd ↑ | GSM8K (50) ↑ |
| :-: | :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `1` | `exact` | `48.53` | `28` | `21.0` | `3,365` | `26.86` | `77.0%` (`46%`) | **`65.5%`** | `42.0%` (21/50) |
| `1` | `share_first` | `47.66` | `28` | `21.0` | `3,365` | `26.86` | `77.0%` (`46%`) | **`65.5%`** | `42.0%` (21/50) |
| `2` | `exact` | `29.40`* | `32` | `24.0` | `3,531` | **`26.81`** | `82.0%` (`60%`) | `64.5%` | `42.0%` (21/50) |
| `2` | `share_first` | `30.08`* | **`28`** | **`21.0`** | **`3,363`** | `26.86` | `81.5%` (`58%`) | `64.5%` | `44.0%` (22/50) |
| `3` | `exact` | `29.47`* | `36` | `27.0` | `3,701` | `26.88` | `84.5%` (`66%`) | `64.5%` | `46.0%` (23/50) |
| `3` | `share_first` | `30.74`* | **`28`** | **`21.0`** | **`3,365`** | `26.96` | `83.5%` (`64%`) | `64.5%` | `42.0%` (21/50) |
| `4` | `exact` | `31.60`* | `40` | `30.0` | `3,867` | `27.10` | **`85.0%`** (`68%`) | `62.5%` | **`48.0%`** (24/50) |
| `4` | `share_first` | `28.09`* | **`28`** | **`21.0`** | **`3,363`** | `27.20` | **`85.0%`** (`68%`) | `63.5%` | `46.0%` (23/50) |

*\*Noisy prefill/decode timings (`prefill_ms: 483 / 770 / 221 ms` at `T=2/3/4`) reflect macOS MPS/thermal jitter over a ~64-min run; KV and driver memory match the LoRA run identically.*

- **LoRA overfitting confirmed:** At `T=4 exact` vs. `v0` (`26/50`), **No-LoRA** lost `9` and gained `7` (net **`-2`**, `24/50`), whereas **LoRA** lost `13` and gained `6` (net **`-7`**, `19/50`). Head-to-head at `T=4 exact`: No-LoRA solved `7` problems LoRA missed vs. `2` LoRA-only wins. LoRA strongly wins **in-distribution** (`PPL 23.8 vs. 26.9`, `VarTrk 98% vs. 85%`), while frozen base weights preserve `GSM8K`.
- **Monotonic loop scaling:** Without LoRA, extra loops cleanly improve both **`VarTrack` (`77.0% → 85.0%`, `d6: 46% → 68%`)** and **`GSM8K` (`42.0% → 48.0%`, `T1→T4: +6/-3`, `10/50` flips vs. `22/50` with LoRA)**, with `null_pred = 0` across all runs (`hit_max_tokens = 4–8/50`). *(Caveat: `n = 50`, so 1 question = `2%`.)*
- **`share_first` without LoRA:** Drops `T=4` KV from `30 → 21 MB` (driver **`-504 MB`**) with only **`+0.10` PPL**, identical `VarTrack` (`85.0%`), **`+1.0%` `ModAdd`**, and `-1` on `GSM8K` (`23/50` vs. `24/50`).
- **Implication for `v4` (Adaptive Early Exit):** `v2_ablation_gate_step_anchor.pt` is a strong companion checkpoint to LoRA for `v4`, since it exhibits a real `T=1 → 4` accuracy gradient on both `VarTrack` and `GSM8K`.

## `v4` — Test-Time Adaptive Early Exit

Purely inference-time (no retraining): halts each single-token decode step (`query_len = 1`, `batch_size = 1`) once a stopping rule triggers (`src/looped_llm/modeling/early_exit.py`), defaulting to **`rel_delta = ||h_t - h_{t-1}|| / (||h_{t-1}|| + eps) < threshold`**. Also supports `entropy` and `max_prob` (note: `Qwen3-0.6B`'s `lm_head` is ~`155M` params, so output-confidence checks add substantial overhead vs. nearly free `rel_delta`).

- **Exact vs. approximate KV carry-over:** With `halt_during_prefill=false`, `Prelude` KV, `core` KV for `1..t*`, and `Coda` KV (computed from `h_{T_max}` on prefill and `h_{t*}` on decode) are **exact**. In `exact` mode, skipped `core` slots `t*+1..T_max` carry over trailing `(K_{t*}, V_{t*})` (projected from `h_{t*-1}`) via `LoopKVCache.carry_over_core(...)` as an **approximation** to keep all slots aligned in `seq_len`. In `share_first` mode, carry-over is a **no-op** because `t >= 2` already reads loop `1`'s buffer.

### Run `v4` Sweeps
```bash
# Mac M3 default sweep (No-LoRA, rel_delta, exact KV, 50 GSM8K samples)
uv run python scripts/run_adaptive_v4.py --config configs/qwen3_0.6b_v4_mac.yaml

# Zoomed Pareto knee with share_first (no carry-over copies, 21 MB flat KV)
uv run python scripts/run_adaptive_v4.py --config configs/qwen3_0.6b_v4_mac.yaml \
  --modes share_first --thresholds 0.0 0.05 0.055 0.06 0.065 0.075 \
  --run-name qwen3_0.6b_v4_nolora_sf_zoom_mac

# Google Colab (n=100 GSM8K, exact + share_first; see notebooks/colab_v4_adaptive.ipynb)
uv run python scripts/run_adaptive_v4.py --config configs/qwen3_0.6b_v4_colab.yaml
```

### Mac M3 — Coarse `exact` Sweep (`v2_ablation_gate_step_anchor.pt`, `40` slots / `30.0 MB`, `50` GSM8K)
| `thr` (`rel_delta`) | Bench `avg_loops` | Bench `tok/s` ↑ | GSM8K `avg_loops` | GSM8K `tok/s` ↑ | Speedup | GSM8K (50) ↑ | vs `thr=0.0` | Exit Split (`1/2/3/4`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.0` (`T=4` ref) | `4.00` | `33.79` | `4.00` | `30.90` | `1.00×` | **`48%`** (24/50) | ref | `0 / 0 / 0 / 100%` |
| `0.03` | `4.00` | `33.11` | `4.00` | `31.20` | `1.01×` | **`48%`** (24/50) | `50/50` same | `0 / 0 / 0 / 100%` |
| **`0.05`** | `3.47` | `34.94` | `3.79` | `31.90` | `1.03×` | **`48%`** (24/50) | **`50/50` same** | `0 / 7.4 / 6.4 / 86.2%` |
| **`0.08`** | `2.02` | `40.86` | **`2.01`** | **`37.83`** | **`1.22×`** | `46%` (23/50) | `45/50` (`+2/-3`) | `0 / 99.4 / 0.2 / 0.4%` |
| `0.15` | `2.00` | `37.27` | `2.00` | `36.76` | `1.19×` | `46%` (23/50) | `45/50` (`+2/-3`) | `0 / 100 / 0 / 0%` |
| `1.0` (`T=1` ref) | `1.00` | **`44.07`** | `1.00` | **`41.49`** | **`1.34×`** | `42%` (21/50) | `41/50` (`+3/-6`) | `99.6 / 0.4 / 0 / 0%` |

### Mac M3 — Zoomed `share_first` Sweep (`v2_ablation_gate_step_anchor.pt`, `28` slots / `21.0 MB` flat KV, `50` GSM8K)
| `thr` (`rel_delta`) | Bench `avg_loops` | Bench `tok/s` ↑ | GSM8K `avg_loops` | GSM8K `tok/s` ↑ | Speedup | GSM8K (50) ↑ | vs `thr=0.0` | Exit Split (`2/3/4`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.0` (`T=4` ref) | `4.00` | `34.38` | `4.00` | `31.97` | `1.00×` | **`46%`** (23/50) | ref | `0 / 0 / 100%` |
| `0.05` | `3.95` | `33.79` | `3.94` | `31.99` | `1.00×` | **`46%`** (23/50) | `50/50` same | `1.8 / 2.2 / 96.0%` |
| `0.055` | `3.45` | `35.37` | `3.54` | `32.42` | `1.01×` | **`46%`** (23/50) | `46/50` (`+2/-2`) | `16.1 / 14.0 / 69.9%` |
| **`0.06`** *(sweet spot)* | `2.67` | **`38.60`** | **`2.88`** | **`35.52`** | **`1.11×`** | **`46%`** (23/50) | `44/50` (`+3/-3`) | **`47.6 / 17.3 / 35.2%`** |
| `0.065` | `2.22` | `40.62` | `2.44` | `36.74` | `1.15×` | `38%` (19/50)* | `40/50` (`+3/-7`) | `71.8 / 12.4 / 15.8%` |
| `0.075` | `2.13` | **`41.18`** | `2.08` | **`38.31`** | **`1.20×`** | `44%` (22/50) | `41/50` (`+4/-5`) | `94.7 / 2.6 / 2.7%` |

*\*Greedy-cascade variance at `n = 50` (SE ≈ `7%`); Colab config runs `n = 100` to confirm the knee with tighter error bars.*

### Key Takeaways from `v4`
- **Anchor parity:** `thr=0.0` (`exact`: `24/50`, `share_first`: `23/50`) and `thr=1.0` (`exact`: `21/50`) reproduce `v3` No-LoRA identically.
- **Why gating creates a narrow transition band:** Scalar `gate_alpha ≈ 0.11` for loops `2–4` compresses `rel_delta` into `~0.048–0.058` (while loop `1` sits at `~0.71`). Inside `[0.050, 0.075]`, `avg_loops` dials smoothly **`4.00 → 2.08`**.
- **Best balanced operating point:** `thr = 0.06` (`share_first`) genuinely mixes depths (`47.6% / 17.3% / 35.2%` across loops `2/3/4`, `avg_loops = 2.88`), ties `T=4` accuracy (`46%`), runs **`+11.1%` faster**, and holds KV flat at **`21.0 MB`**.
- **`share_first` beats `exact` at matching `avg_loops`:** Skipping `carry_over_core` copies lifts throughput at both `T=4` (`31.97` vs `30.90 tok/s`) and `avg ≈ 2.0` (`38.31` vs `37.83 tok/s`) while saving `30%` KV memory.
