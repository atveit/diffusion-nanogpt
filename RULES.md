# Diffusion-NanoGPT — Formal Competition Rules & Anti-Gaming Specification

This document defines the binding rules for all official **Diffusion-NanoGPT** records, adapted from [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) and extended to address the unique mathematical and anti-gaming requirements of discrete diffusion language models.

---

## 1. Mathematical Definition of the Target Metric

### 1.1 Vocabulary & Valid Probability Distribution
- The data stream uses the GPT-2 BPE tokenizer with real vocabulary $\mathcal{V} = \{0, 1, \dots, 50256\}$ ($|\mathcal{V}| = 50{,}257$).
- Special token `MASK_ID = 50257` (and padded indices `50258..50303`) are **not** valid target tokens.
- During evaluation, the locked harness slices model logits to `logits[..., :50257]` and applies FP32 `log_softmax` over $\mathcal{V}$ only. This guarantees that $p_\theta(\cdot \mid x_t)$ is a valid normalized probability distribution over $\mathcal{V}$ with zero probability mass placed on `[MASK]` or padding tokens.

### 1.2 Continuous-Time Absorbing-State NELBO
Under the linear absorbing (masked) diffusion forward process with survival probability $\bar{\alpha}_t = 1 - t$ for $t \in [\epsilon, 1]$ (where $\epsilon = 10^{-3}$), each token $x_{0,i}$ is independently replaced with `MASK_ID` with probability $t$ and preserved with probability $1 - t$.

The continuous-time negative Evidence Lower Bound (NELBO) per token is:
$$\text{NELBO}_{\text{MDLM}}(x_0) = \frac{1}{N} \, \mathbb{E}_{t \sim \text{Uniform}(\epsilon, 1)} \, \mathbb{E}_{M_t \sim \text{Bernoulli}(t)^N} \left[ \frac{1}{t} \sum_{i \in M_t} -\log p_\theta\!\left(x_{0,i} \mid x_t\right) \right]$$

**Why this is a strict, valid upper bound on exact NLL:**
1. For a factorized unigram distribution $p_\theta(a \mid x_t) = q(a)$ with cross-entropy $H$, $\mathbb{E}_{M_t}[\frac{1}{t}\mathbf{1}_{i \in M_t}] = 1$, so $\text{NELBO} = H$ identically.
2. Because conditioning on fewer unmasked tokens cannot decrease optimal cross-entropy, the expected per-masked-token cross-entropy $f(t)$ is monotonically non-decreasing in $t$, so averaging over $[\epsilon, 1]$ upper-bounds $\int_0^1 f(t)\,dt \ge -\frac{1}{N} \log p_\theta(x_{1:N})$ (with truncation gap $< 0.001$ nats at $\epsilon = 10^{-3}$).

### 1.3 Block Diffusion NELBO (Track 1)
Partition each sequence $x_0$ of length $L$ into contiguous blocks $x^{(1)}, \dots, x^{(K)}$ of uniform block size $B \ge 16$ ($L$ divisible by $B$). By the chain rule across blocks and absorbing-state NELBO within each block:
$$\text{NELBO}_{\text{BD}}(x_0) = \frac{1}{L} \sum_{b=1}^{K} \mathbb{E}_{t_b \sim \text{Uniform}(\epsilon, 1)} \, \mathbb{E}_{M_b \sim \text{Bernoulli}(t_b)^B} \left[ \frac{1}{t_b} \sum_{i \in M_b} -\log p_\theta\!\left(x^{(b)}_i \;\middle|\; x^{(<b)},\; \tilde{x}^{(b)}_{t_b}\right) \right]$$

where $x^{(<b)}$ are the clean prefix blocks strictly preceding block $b$, and $\tilde{x}^{(b)}_{t_b}$ is block $b$ masked at rate $t_b$.

---

## 2. Locked Evaluation Harness Specification (`eval/harness.py`)

To make validation **low-variance, reproducible, and ungameable**, official validation MUST be executed by [`eval/harness.py`](eval/harness.py) without modification:

1. **Dataset:** First `10,485,760` tokens (`20 * 524,288`) of `data/fineweb10B/fineweb_val_000000.bin`, segmented into `10,240` evaluation sequences of length `L = 1024`.
2. **Stratified Continuous $t$-Grid:**
   - The interval $[\epsilon, 1]$ ($\epsilon = 10^{-3}$) is partitioned into **$G = 16$ equal strata**.
   - Every evaluation pass assigns each unit (sequence in Tracks 2/3; block of size $B$ in Track 1) to a stratum $g \in \{0, \dots, 15\}$ in deterministic balanced order, and draws a **continuous** value $t_u = \epsilon + (1 - \epsilon) \frac{g + u_u}{G}$ using a locked deterministic PRNG (`EVAL_SEED = 20261203`).
   - Continuous jitter within each stratum prevents competitors from overfitting a small discrete table of $t$ values, while the locked PRNG eliminates evaluation noise between runs.
3. **Evaluation Passes (`K_EVAL = 2` for final validation):**
   - Official final validation runs `K_EVAL = 2` full stratified passes over the 10,485,760 validation tokens (`20,971,520` token evaluations, Monte Carlo mask-count standard error $\approx 0.00053$ nats).
   - Intermediate validation logs during training may use `K_EVAL = 1` (not counted toward wall-clock training time).
4. **Unbiased Token Normalization:**
   - The harness accumulates $\sum_u \frac{1}{t_u} \sum_{i \in M_u} \text{CE}(x_{0,i}, \text{logits}_{u,i})$ in `float64` across all ranks and divides by the exact total token count $K_{\text{eval}} \times 10{,}485{,}760$.
   - The diagnostic mean effective weight $\bar{w} = \frac{1}{N_{\text{eval}}} \sum_u \frac{|M_u|}{t_u}$ is also printed in every log and must stay near `1.000` (locked by seed).
5. **No Test-Time Optimization:**
   - `eval/harness.py` executes strictly under `torch.no_grad()` and `model.eval()`.
   - Competitors may NOT perform gradient updates, parameter nudging, or state mutation across validation sequences during evaluation (same rule as `modded-nanogpt`'s ban on untimed test-time training).

---

## 3. Anti-Gaming & Canary Invariance Rules

### 3.1 Automated Canary Leakage Checks
Before official final validation runs, `eval/harness.py` executes deterministic **canary perturbation tests** on the submitted model's `eval_fn`:

- **Track 1 (Block Diffusion, $B \ge 16$):**
  1. Asserts `block_size >= 16` and `1024 % block_size == 0`.
  2. Mutates `x_clean` inside block $b$ and all future blocks $> b$ while holding `x_clean` for blocks $< b$ and `x_noisy` for block $b$ fixed.
  3. Asserts `max_abs_diff(logits_orig[:, block_b], logits_mutated[:, block_b]) <= 1e-4`.
  4. Mutates `x_noisy` in blocks $\ne b$ while holding `x_clean[< b]` and `x_noisy[b]` fixed, and asserts `logits[:, block_b]` is invariant ($\le 10^{-4}$).
  - *Why:* Mathematically proves block $b$ cannot peek at clean tokens in block $\ge b$ (blocking AR collapse and ground-truth leakage) or noisy tokens from other blocks.
- **Track 2 & Track 3 (Full Bidirectional MDLM):**
  1. `eval/harness.py` ONLY passes `(x_noisy, t)` to the model — ground-truth `x_0` is never exposed to the model at masked positions.
  2. Mutates masked positions in the ground-truth target tensor (unreachable by the model) and asserts determinism across two identical calls (blocking stochastic test-time tricks or hidden state accumulation across batches).
- **All Tracks (Valid Distribution & No NaN/Inf):**
  - Asserts output logits are finite (`torch.isfinite`) and have last dimension $\ge 50{,}257$.

### 3.2 Preventing AR Collapse & Per-Track Rules
- **Track 1a (Block Diffusion Sprint, $\le 3.40$ NELBO) & Track 1b (Block Diffusion Full, $\le 3.28$ NELBO):**
  - Block size $B$ MUST be $\ge 16$ during evaluation (`eval/harness.py` enforces `block_size >= 16` and `1024 % block_size == 0`).
  - You may train with any schedule, auxiliary losses (e.g., variable block sizes, AR warmstart, or continuous-time schedule tricks) **provided** the final evaluated model satisfies the Track 1 $B \ge 16$ canary test and is evaluated at $B \ge 16$ in `eval/harness.py`.
  - *Note on training-time freedom:* Just like `modded-nanogpt` allows multi-token prediction and prefix auxiliary losses during training as long as validation is a valid model, Diffusion-NanoGPT allows training-time tricks (schedule warmup, curriculum, auxiliary losses, EMA, etc.) as long as the final model passes all locked eval & canary checks.
- **Track 2 (Full Bidirectional MDLM, $\le 3.28$ NELBO):**
  - Model MUST be a pure bidirectional denoiser receiving only `x_noisy` (and optionally `t`) at evaluation time — no clean prefix blocks.
- **Track 3 (Data-Constrained Diffusion, 20M Unique Tokens, $\le 300.0\text{ s}$ Cap):**
  - Strictly caps training data to `tokens[:20_000_000]` of `fineweb_train_000001.bin`. No external datasets, no pretrained weights, no reading beyond token index `19,999,999`. Multi-epoch shuffling/augmentation over those 20M tokens is allowed.
  - Hard synchronized training wall-clock ceiling: **`TRAIN_TIME_S <= 300.0`** (5.0 minutes on 8×H100 SXM; untimed dummy warmup and validation excluded).
  - May use either Full Bidirectional MDLM or Block Diffusion ($B \ge 16$), evaluated through `eval/harness.py` with its corresponding canary checks.
  - **Winner criterion:** Lowest mean validation NELBO under the `300.0 s` cap, verified against the prior record's runs via a one-sided two-sample Welch's $t$-test ($p < 0.01$). Once Baseline #0 (AR on 20M tokens) is calibrated, maintainers may also publish a fixed-target speedrun sub-milestone below the AR overfitting floor.

---

## 4. Timing, Compilation, and Statistical Significance Rules

Inherited directly from `modded-nanogpt`:

1. **Reference Hardware:** 8× NVIDIA H100 SXM (80GB). Official records must beat the previous record when baselined on the same machine.
2. **Untimed Dummy Warmup:**
   - Before starting the training timer, scripts may run a short warmup loop on **synthetic dummy tokens** (never real FineWeb tokens) to trigger `torch.compile`, Triton kernel autotuning, and CUDA-graph capture.
   - After warmup, all model weights and optimizer states MUST be freshly initialized (or reset to init) before the timer starts.
3. **What Is Timed:**
   - Wall-clock time from the start of training step 0 until the end of the final training step (synchronized via `torch.cuda.synchronize()` and `dist.barrier()`).
   - Intermediate and final validation passes are untimed.
   - Data loading, noise/mask generation, forward, backward, gradient communication, and optimizer steps ARE timed.
4. **No Extra `torch.compile` / Inductor Flags:**
   - Do not add `torch._inductor.config.*` flags (such as `coordinate_descent_tuning`) or custom compile flags that push untimed compilation past a few minutes. Standard `torch.compile(model, dynamic=False)` is allowed.
5. **Statistical Significance ($p < 0.01$):**
   - For fixed-target tracks (Track 1, Track 2, and Track 3 once calibrated), submissions changing ML/training dynamics must supply enough independent run logs (different random seeds) such that a one-sided one-sample $t$-test (`scipy.stats.ttest_1samp(losses, target, alternative='less')`) achieves **$p < 0.01$**.
   - Use `python eval/verify_pvalue.py --target 3.28 --logs path/to/logs/*.txt`.
   - For pure systems/kernel optimizations that produce bit-identical or mathematically equivalent updates, the multi-run $p$-value requirement may be waived (subject to maintainer verification).
6. **Full Source Logging:**
   - Every run log MUST embed the full source code of the training script and model package at the top of the log file (identical to `modded-nanogpt`).

---

## 5. Discretionary Maintainer Guidelines

Directly aligned with `modded-nanogpt`:
1. **Readability vs. speedup tradeoff:** A clean 200-line Triton kernel saving 1 second is welcome; 500 lines of convoluted code for a 20 ms gain may be declined.
2. **Target buffer:** Records should maintain a small (~0.001–0.002) margin below the target NELBO so verification doesn't require 100+ runs; PRs that merely spend the previous record's margin by trimming steps without a true algorithmic or systems speedup will be declined.
3. **No tampering with `eval/harness.py`:** PRs touching `eval/harness.py` are automatically rejected unless part of an explicit maintainer-approved version bump of the benchmark.

---

## 6. Submission Checklist

Before opening a record PR:
- [ ] `git diff eval/harness.py` is empty.
- [ ] Canary leakage checks report `PASS` in every submitted run log.
- [ ] `python eval/verify_pvalue.py` reports `PASS (p < 0.01)`.
- [ ] Baseline (previous record) and new record were timed back-to-back on the same 8×H100 SXM node.
- [ ] Full logs (with embedded code) are saved under `records/<track>/<YYYY-MM-DD_ShortName>/`.
