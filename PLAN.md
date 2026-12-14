# Looped Transformers — Learning, Implementation & Benchmarking Plan

## 1. Objective
Learn, understand, and implement a **Looped Transformer** (depth-recurrent LLM) starting from a small, modern open-weight HuggingFace model, and benchmark its accuracy, reasoning behavior, and systems efficiency (memory, throughput, KV caching) on a feasible evaluation suite.

All code will be engineered to run smoothly on both:
- **Local Machine:** Apple Silicon Mac M3 (16 GB unified memory, PyTorch `mps` backend)
- **Cloud:** Google Colab (T4 15 GB VRAM free tier, or L4/A100 on Pro)

---

## 2. Target Models (HuggingFace)

To balance modern architecture, learning clarity, and compute feasibility on 15–16 GB memory:

| Role | Model | Params | Why It Fits |
| :--- | :--- | :--- | :--- |
| **Fast Sandbox / Unit Testing** | `HuggingFaceTB/SmolLM2-135M` | ~135M | Runs in seconds on CPU/MPS; ideal for debugging loop mechanics, KV-cache invariants, and uptraining scripts. |
| **Primary Conversion Target** | `Qwen/Qwen3-0.6B` | ~0.6B (28 layers) | Uniform pure-Transformer architecture (GQA, RoPE, SwiGLU, RMSNorm, QK-Norm); fits in ~1.2 GB fp16/bf16, leaving ample headroom for activations, LoRA uptraining, and multi-loop KV cache on M3 16GB & Colab T4. |
| **Future Stretch (`v5+`)** | `Qwen/Qwen3.5-0.8B` | ~0.8B | 3:1 hybrid architecture (Gated DeltaNet linear attention + Gated Attention). Revisit after `Qwen3-0.6B` upcycling and KV caching work end-to-end. |

---

## 3. Feasible Benchmark Suite

Because looping trades **compute (effective depth)** for **parameter count**, our benchmark suite will measure both **capability** and **systems cost**:

1. **Sanity & Language Modeling**
   - **WikiText-2** (perplexity on validation split) — confirms looping/uptraining preserves general language modeling.
2. **Controlled Multi-Step / Algorithmic Reasoning (Depth-Sensitivity Tests)**
   - Synthetic tasks where shallow networks struggle and extra recurrent depth helps (e.g., multi-step variable tracking, modular/multi-digit arithmetic, parity/state tracking).
   - Very fast to evaluate (seconds) and easy to sweep across loop counts $T \in \{1, 2, 3, 4, 6\}$.
3. **Real-World Small-Model Reasoning (Fixed Subsets for Fast Iteration)**
   - **ARC-Challenge** (multiple-choice log-likelihood scoring — no slow autoregressive generation).
   - **GSM8K** (e.g., 100-question stratified dev slice locally; full test set on Colab).
4. **Systems & Diagnostic Metrics**
   - **Throughput:** Prefill tokens/sec and Decode tokens/sec.
   - **Memory:** Peak MPS / CUDA memory across sequence lengths and loop counts $T$.
   - **Internal Loop Diagnostics:** Cosine similarity $\cos(h_t, h_{t-1})$, hidden-state norm $\|h_t\|$, and **Logit Lens** per loop iteration $t$.

---

## 4. Versioned Implementation Roadmap

### `v0` — Scaffolding, Device Abstraction & Baseline Harness
**Goal:** Reproducible project setup and ground-truth numbers for the unmodified base model.
- Project layout:
  - `src/looped_llm/` (core library)
  - `configs/` (YAML configs for `mac_m3` and `colab_t4`)
  - `scripts/` (CLI entrypoints for eval, train, bench)
  - `notebooks/` (thin Google Colab runner notebooks importing `src/`)
  - `tests/` (unit tests for numerical equivalence & cache shapes)
- Device/precision helper (`mps` / `cuda` / `cpu`, safe `bf16`/`fp16` selection, MPS memory cache clearing).
- Baseline benchmark run on `SmolLM2-135M` and `Qwen3-0.6B` ($T=1$ standard forward pass).

---

### `v1` — Core Looped Transformer (Correctness First, No KV Cache)
**Goal:** Understand and implement the core depth-recurrent architecture cleanly from scratch.
- **Tri-Partite Decomposition** of a pretrained decoder-only model:
  - **Prelude** (layers $0 \dots k-1$): maps token embeddings into latent representation space.
  - **Shared Core** (layers $k \dots k+m-1$): executed $T$ times sequentially.
  - **Coda** (layers $k+m \dots L-1$): projects refined latent states to final norm & LM head.
- **Weight Initialization / Collapse Strategies** (converting a $L$-layer model into a looped core):
  - Single middle-layer slice vs. averaged layer weights ($W_{\text{shared}} = \frac{1}{m}\sum W_i$) vs. grouped block looping (e.g., 4-layer core repeated $T$ times).
- **Zero-Shot Diagnostics:** Measure perplexity and hidden-state drift across $T=1,2,3,4$ *before* any uptraining to observe why naive looping breaks.
- **Naive Generation:** Full-sequence recomputation decoding (no KV cache) as the reference oracle for later versions.

---

### `v2` — Stabilizers & Uptraining (Teaching the Model to Loop)
**Goal:** Adapt the converted model so extra loops improve representation quality instead of drifting.
- **Loop-Aware Architectural Stabilizers:**
  - **Step / Iteration Embeddings:** Learned vector $e_t$ added at the start of loop iteration $t$.
  - **Input Injection / Anchor Residual:** Feeding the prelude output $h_{\text{prelude}}$ back into each loop iteration (e.g., gated skip or projection, similar to Recurrent Depth / Huginn) so the core does not lose original token context.
  - **Loop Stabilization Gate:** Learnable residual mixing $\sigma(g_t) \cdot f_{\text{core}}(h_t) + (1 - \sigma(g_t)) \cdot h_t$.
- **Compute-Feasible Uptraining (Mac M3 16GB & Colab T4):**
  - Freeze embeddings (and optionally prelude/coda initially); apply **LoRA** or selective unfreezing to the shared core + full training of lightweight loop gates/embeddings.
  - **Loop Curriculum + Random $T$ Sampling:** Warm up at $T=1$, then sample $T \sim \{1, 2, 3, 4\}$ per batch so the model generalizes across depths.
  - **Intermediate / Deep Supervision:** Optional KL-distillation from the original un-looped teacher model + weighted cross-entropy loss across loop steps $t$.

---

### `v3` — KV Caching & Inference Optimizations
**Goal:** Make autoregressive generation fast and memory-efficient for looped depth.
- **The Looped KV-Cache Problem:**
  - In a looped model with $m$ core layers and $T$ loops, each token generates $m \cdot T$ distinct KV states in the core (because the hidden state $h_t$ changes on every loop $t$!).
- **Core Implementations:**
  1. **Loop-Indexed KV Cache:** Extend standard `DynamicCache` to index by `(layer_idx, loop_step)` — exact mathematical equivalence to `v1` uncached forward pass (verified by unit tests: max diff $< 10^{-4}$).
  2. **Cross-Loop KV Sharing / Reuse (Optimization):** Compare exact loop-indexed KV cache against memory-saving approximations (e.g., sharing K/V from the final loop or first loop across iterations to reduce KV memory by up to $T\times$).
  3. **Backend Optimizations:** PyTorch `F.scaled_dot_product_attention` (SDPA), `torch.compile` where compatible with MPS/CUDA, and chunked prefill to avoid OOM on 16GB devices.

---

### `v4` — Newer Research Ideas & Adaptive Test-Time Compute
**Goal:** Explore recent 2025–2026 looped transformer ideas and test-time compute trade-offs.
- **Dynamic Early Exit (Adaptive Depth per Token):**
  - Halting rules: hidden-state convergence ($\|h_t - h_{t-1}\| / \|h_t\| < \epsilon$), logit entropy threshold, or a tiny learned halting head (Ouro/PonderNet style).
  - Solving the **KV-Cache Carry-Over** problem when token $i$ exits at $t=2$ while token $i+1$ runs to $t=4$ (freezing/reusing token $i$'s last KV state for later queries).
- **Mechanistic Interpretability (Logit Lens & Fixed-Point Analysis):**
  - Inspect what the model predicts at $t=1, 2, 3, 4$ on GSM8K / algorithmic prompts to see iterative self-correction happening inside latent space.
- **Latent Looping vs. Explicit CoT Benchmark:**
  - Iso-FLOP comparison: e.g., $T=1$ with verbose Chain-of-Thought tokens vs. $T=3$ with shorter generation.
- **Speculative / Self-Drafting Decode (Bonus):**
  - Use $t=1$ (fast shallow pass) to draft tokens and $t=T$ (deep pass) to verify in parallel.

---

## 5. Proposed Repository Structure

```text
llm-looped-transformers/
├── PLAN.md
├── README.md
├── pyproject.toml
├── configs/
│   ├── smollm2_135m_mac.yaml
│   ├── qwen3_0.6b_mac.yaml
│   └── qwen3_0.6b_colab.yaml
├── src/
│   └── looped_llm/
│       ├── device.py          # MPS / CUDA / CPU & dtype helpers
│       ├── modeling/          # v1 core wrapper, v2 stabilizers, v3 loop KV cache
│       ├── training/          # v2 uptraining, LoRA, deep supervision, curriculum
│       ├── eval/              # WikiText-2, synthetic depth tasks, ARC, GSM8K
│       └── bench/             # latency, throughput, peak memory, logit lens
├── scripts/
│   ├── run_baseline.py
│   ├── run_eval.py
│   ├── run_uptrain.py
│   └── run_bench.py
├── notebooks/
│   └── colab_runner.ipynb
└── tests/
    ├── test_loop_equivalence.py
    └── test_kv_cache.py
```
