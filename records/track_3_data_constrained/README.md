# Track 3 Records — Data-Constrained Diffusion (20M Unique Tokens)

Training data rule: **strictly the first 20,000,000 tokens** of `fineweb_train_000001.bin` (unlimited epochs).
Official target: **Lowest validated stratified NELBO** within **$\le 5.0$ minutes** on **8× NVIDIA H100 SXM** (to be converted to a fixed speedrun target below the calibrated AR 20M-token overfitting floor once Baseline #0 is logged).

Submit new records as subdirectories named `YYYY-MM-DD_ShortName/` containing:
- Full run logs (with embedded source code and `CANARY: PASS`)
- `README.md` with summary, timing/NELBO comparison vs. prior record on the same hardware, and `verify_pvalue.py` output.
