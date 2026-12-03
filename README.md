# Diffusion-NanoGPT

This repository hosts the **Diffusion-NanoGPT Speedrun** — a competitive benchmark inspired by [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), searching for the fastest algorithms to train discrete **Masked Diffusion** and **Block Diffusion** language models on **8× NVIDIA H100 SXM GPUs** using the [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) dataset.

> **Why a separate competition from `modded-nanogpt`?**
> In standard autoregressive (AR) `modded-nanogpt`, the winning path is purely causal next-token prediction. Discrete diffusion models trade single-pass AR sample efficiency for parallel any-order decoding, bidirectional conditioning, and dramatically stronger multi-epoch data efficiency. This benchmark standardizes **four baseline tracks** and a **locked deterministic stratified NELBO harness** so diffusion breakthroughs (architectures, schedules, variance-reduced ELBOs, optimizers, and kernels) can be compared apples-to-apples without collapsing back into AR.

---

## Competition Tracks (8× NVIDIA H100 SXM)

All tracks evaluate on the **first 10,485,760 tokens** of the FineWeb validation set (`fineweb_val_000000.bin`, GPT-2 tokenizer, 50,257 real vocabulary tokens) via the locked evaluation harness [`eval/harness.py`](eval/harness.py).

| Track | Model Class | Training Data Rule | Official Metric & Target | Est. Optimized (8×H100) |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1a: Block Diffusion (Sprint)** | Block-causal across blocks, bidirectional masked diffusion within blocks (**block size $B \ge 16$**) | Fixed FineWeb10B stream (unlimited shards, no stream edits) | **$\le 3.40$** stratified NELBO ($p < 0.01$) | ~45 – 60 s |
| **Track 1b: Block Diffusion (Full)** | Block-causal across blocks, bidirectional masked diffusion within blocks (**block size $B \ge 16$**) | Fixed FineWeb10B stream (unlimited shards, no stream edits) | **$\le 3.28$** stratified NELBO ($p < 0.01$) | ~1.5 – 2.3 min |
| **Track 2: Full MDLM** | Full bidirectional masked diffusion (no clean prefix blocks; any-order denoiser) | Fixed FineWeb10B stream (unlimited shards, no stream edits) | **$\le 3.28$** stratified NELBO ($p < 0.01$) | ~7 – 10 min |
| **Track 3: Data-Constrained** | Full bidirectional masked diffusion (or Block Diffusion $B \ge 16$) | **Strictly first 20,000,000 tokens** of `fineweb_train_000001.bin` (multi-epoch allowed) | **Lowest NELBO in $\le 300.0\text{ s}$** (5.0 min cap; $p < 0.01$ vs prior record) | 2 – 5 min cap |

> **Mathematical meaning of the 3.28 NELBO target:**
> Under the locked continuous-time absorbing-state NELBO, any valid model achieving $\text{NELBO} \le 3.28$ is mathematically guaranteed to define a valid probability model over the 50,257 GPT-2 tokens with exact negative log-likelihood $\le 3.28$ (matching Karpathy's GPT-2 Small / `modded-nanogpt` target).

---

## Summary of Rules

Full legalistic details and anti-gaming proofs live in **[`RULES.md`](RULES.md)**. In short, every official record must:

1. **Keep the data stream fixed:** Do not modify the FineWeb token streams or tokenizer (`kjj0/fineweb10B-gpt2`). Track 3 is additionally capped to the first `20,000,000` tokens of `fineweb_train_000001.bin`.
2. **Do not modify `eval/harness.py`:** Official validation MUST run through the locked deterministic stratified NELBO harness (`eval/harness.py`) and pass its automated **canary anti-leakage checks** (verifying zero peeking at masked tokens or current/future clean blocks, and valid probability normalization strictly over tokens `0..50256`).
3. **Prevent AR collapse:**
   - **Track 1** enforces block size $B \ge 16$ and simultaneous within-block masked evaluation.
   - **Track 2** forbids passing any clean prefix tokens to `forward_eval` (pure bidirectional denoising of $x_t$).
4. **Statistical significance ($p < 0.01$):** Submit enough independent run logs to prove mean val NELBO is strictly below target with one-sided $t$-test $p < 0.01$ via [`eval/verify_pvalue.py`](eval/verify_pvalue.py). (Waived for pure systems/kernel PRs that leave math unchanged.)
5. **No extra `torch.compile` / inductor flags:** Same as `modded-nanogpt` (no `coordinate_descent_tuning` or hidden compile flags that inflate untimed compile latency).
6. **Untimed dummy warmup only:** Kernel compilation and CUDA-graph warmup run on synthetic dummy data before the timer starts. No untimed training steps or test-time gradient updates.
7. **Same-hardware baselining & readability:** New records must beat the previous record on the same 8×H100 SXM machine without disproportionately degrading codebase readability.

---

## Quickstart

### 1. Install dependencies & download FineWeb10B shards
```bash
pip install -r requirements.txt
pip install torch==2.10 --index-url https://download.pytorch.org/whl/cu128

# Downloads fineweb_val_000000.bin + first 9 train shards (900M tokens; 1 shard suffices for Track 3)
python data/cached_fineweb10B.py 9
```

### 2. Run the baseline trainer
```bash
# Track 1a: Block Diffusion Sprint (B=16, target <= 3.40) on 8xH100
./run.sh block_sprint

# Track 1b: Block Diffusion Full (B=16, target <= 3.28) on 8xH100
./run.sh block_full

# Track 2: Full Bidirectional MDLM (target <= 3.28) on 8xH100
./run.sh mdlm

# Track 3: Data-Constrained (20M unique tokens, <= 300s cap) on 8xH100
./run.sh data_constrained
```

To run on fewer GPUs (e.g. 1×H100 or 4×B300) for development, set `NPROC`:
```bash
NPROC=1 ./run.sh block_sprint --steps 200 --val-every 50
```

### 3. Verify statistical significance across runs
```bash
python eval/verify_pvalue.py --target 3.28 --logs logs/*.txt
```

### 4. Run local unit & anti-gaming verification tests (CPU-friendly)
```bash
python -m unittest discover -s tests -v
```

---

## Baseline Architecture & Systems Highlights

The starter baseline in [`train_diffusion.py`](train_diffusion.py) and [`diffusion_nanogpt/`](diffusion_nanogpt/) adapts the proven `modded-nanogpt` stack for discrete diffusion:

- **Zero-overhead `[MASK]` token:** Reuses `MASK_ID = 50257` from `modded-nanogpt`'s Tensor-Core-padded `vocab_size = 50304` (GPT-2 real vocab is `0..50256`).
- **Document-masked attention:**
  - **MDLM (Tracks 2 & 3):** Bidirectional attention strictly within `<|endoftext|>` document boundaries.
  - **Block Diffusion (Track 1):** Vectorized `[x_noisy, x_clean]` BD3-LM forward pass — clean blocks attend block-causally; noisy block $b$ attends to clean blocks $< b$ and bidirectionally within noisy block $b$.
- **Stratified $t$-sampling:** Batch-stratified $t \sim \text{Uniform}(\epsilon, 1)$ to cut gradient variance for Muon.
- **Gather-before-`lm_head`:** Projects only masked positions (~50% of tokens on average) through `lm_head` and cross-entropy during training, halving head FLOPs and logit VRAM.
- **Modern NanoGPT backbone:** Half-truncated RoPE, QK-Norm, RMSNorm, ReLU² MLP, U-Net residual skips, value embeddings, logit softcap, and distributed **Muon + AdamW**.

---

## World Record Leaderboards

### Track 1a: Block Diffusion Sprint ($B \ge 16$, $\le 3.40$ NELBO on 8×H100)

| # | Record Time | Val NELBO | Description | Date | Log | Contributors |
| - | - | - | - | - | - | - |
| 0 | *Pending calibration* | — | Starter Block Diffusion ($B=16$) sprint baseline (`./run.sh block_sprint`) | — | [track_1a_block_sprint](records/track_1a_block_sprint/README.md) | Baseline |

### Track 1b: Block Diffusion Full ($B \ge 16$, $\le 3.28$ NELBO on 8×H100)

| # | Record Time | Val NELBO | Description | Date | Log | Contributors |
| - | - | - | - | - | - | - |
| 0 | *Pending calibration* | — | Starter Block Diffusion ($B=16$) full baseline (`./run.sh block_full`) | — | [track_1b_block_full](records/track_1b_block_full/README.md) | Baseline |

### Track 2: Full Bidirectional MDLM ($\le 3.28$ NELBO on 8×H100)

| # | Record Time | Val NELBO | Description | Date | Log | Contributors |
| - | - | - | - | - | - | - |
| 0 | *Pending calibration* | — | Starter Full MDLM baseline (`train_diffusion.py --track mdlm`) | — | [track_2_mdlm](records/track_2_mdlm/README.md) | Baseline |

### Track 3: Data-Constrained (20M Unique Tokens, $\le 5$ min on 8×H100)

| # | Best Val NELBO | Time | Epochs | Description | Date | Log | Contributors |
| - | - | - | - | - | - | - | - |
| 0 | *Pending calibration* | — | — | Starter Data-Constrained MDLM baseline (`train_diffusion.py --track data_constrained`) | — | [track_3_data_constrained](records/track_3_data_constrained/README.md) | Baseline |

---

## Multi-Hardware Reference Estimates (Informational)

Official leaderboards are standardized on **8× NVIDIA H100 SXM** (matching `modded-nanogpt`). For contributors exploring next-generation hardware (unofficial / future hardware tracks), projected time-to-loss estimates are summarized below:

| Hardware Setup | Precision | Est. Block Diffusion ($B=16$, ~3.40 ELBO) | Est. Full MDLM (3.28 exact NLL) | Porting Friction |
| :--- | :--- | :--- | :--- | :--- |
| **8× NVIDIA H100 SXM** *(Official)* | BF16 / FP8 | 45–60 s | 4.5–6 min | Baseline (CUDA / Triton / FA3) |
| 4× NVIDIA B300 SXM6 *(High cloud stock)* | BF16 / FP8 / FP4 | 33–45 s | 3.0–4.5 min | Low–Medium (FA4 + 2× Attention engine; shared HGX caveat) |
| 8× NVIDIA B200 | BF16 / FP8 | 22–32 s | 2.2–3.3 min | Low–Medium (Blackwell Triton / FA4) |
| 8× NVIDIA B300 Ultra | BF16 / FP8 / FP4 | 20–28 s | 1.8–2.8 min | Low–Medium (FA4 + 2× Attention engine) |
| 8× AMD Instinct MI355X | BF16 / FP8 / MXFP6 | 22–35 s | 2.2–3.5 min | Medium (ROCm + Triton / AITER) |
| 8× Google TPU v6e (Trillium) | BF16 | 55–80 s | 5.5–8 min | High (JAX + Pallas / SplashAttention) |
| 8× Google TPU7x (Ironwood) | BF16 / FP8 | 22–35 s | 2.2–3.5 min | High (JAX + Pallas / SplashAttention) |
| 8× AWS Trainium3 | MXFP8 / MXFP4 | 35–55 s | 3.5–5.5 min | High (PyTorch XLA / Neuron NKI) |

---

## Repository Layout

```text
diffusion-nanogpt/
├── README.md                     # Competition overview & leaderboards
├── RULES.md                      # Formal rules, NELBO math & anti-gaming specification
├── Dockerfile                    # Reproducible CUDA 13 + PyTorch 2.10 environment
├── requirements.txt
├── run.sh                        # Multi-GPU launch script
├── train_diffusion.py            # Baseline trainer for all 3 tracks
├── data/
│   └── cached_fineweb10B.py      # FineWeb10B GPT-2 token shard downloader
├── eval/
│   ├── harness.py                # LOCKED deterministic stratified NELBO evaluator + canary tests
│   └── verify_pvalue.py          # One-sided t-test verifier (p < 0.01)
├── diffusion_nanogpt/
│   ├── data.py                   # FineWeb shard reader + doc IDs + Track 3 20M-token cap
│   ├── attention.py              # MDLM bidirectional & BD3-LM vectorized block masks
│   ├── model.py                  # Diffusion NanoGPT architecture
│   ├── optimizer.py              # Distributed Muon + AdamW
│   └── sampling.py               # Parallel confidence-unmasking & block-cached samplers
├── records/                      # Official run logs per track
└── tests/
    └── test_harness_and_math.py  # Automated unit & anti-leakage tests
```
