# Track 1a Records — Block Diffusion Sprint ($B \ge 16$, $\le 3.40$ NELBO)

Official target: **$\le 3.40$ stratified NELBO** on FineWeb val (`eval/harness.py`, `K_EVAL=2`, $p < 0.01$) on **8× NVIDIA H100 SXM**.

Submit new records as subdirectories named `YYYY-MM-DD_ShortName/` containing:
- Full run logs (with embedded source code and `CANARY: PASS`)
- `README.md` with summary, timing comparison vs. prior record on the same hardware, and `verify_pvalue.py --target 3.40` output.
