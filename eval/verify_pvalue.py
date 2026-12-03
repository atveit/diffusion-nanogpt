"""Statistical significance verifier for Diffusion-NanoGPT speedrun submissions.

Runs the same one-sided one-sample t-test as `modded-nanogpt`:
    scipy.stats.ttest_1samp(losses, target, alternative="less")

Usage:
    python eval/verify_pvalue.py --target 3.28 --logs records/track_1_block/.../*.txt
    python eval/verify_pvalue.py --target 3.28 --losses 3.275 3.277 3.276 3.274
"""

from __future__ import annotations

import argparse
import glob
import math
import re
import sys
from pathlib import Path
from typing import Sequence

from scipy import stats

_FLOAT_PATTERN = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_FINAL_NELBO_RE = re.compile(rf"\bFINAL_VAL_NELBO\s*[:=]\s*({_FLOAT_PATTERN})")
_VAL_NELBO_RE = re.compile(rf"\bval_nelbo\s*[:=]\s*({_FLOAT_PATTERN})")
_CANARY_STATUS_RE = re.compile(r"\bCANARY\s*[:=]\s*(PASS|FAIL)\b")


def parse_log_file(log_path: str | Path) -> tuple[float, bool]:
    """Parse final validation NELBO and canary status from a training run log.

    Prefers the last `FINAL_VAL_NELBO: <float>` match; falls back to the last
    `val_nelbo:<float>` match if `FINAL_VAL_NELBO` is not present.
    Canary verification requires at least one `CANARY: PASS` line and zero
    `CANARY: FAIL` lines.
    """
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"Log file not found: {path}")

    text = path.read_text(encoding="utf-8", errors="replace")

    final_matches = _FINAL_NELBO_RE.findall(text)
    if final_matches:
        nelbo = float(final_matches[-1])
    else:
        val_matches = _VAL_NELBO_RE.findall(text)
        if not val_matches:
            raise ValueError(
                f"No FINAL_VAL_NELBO or val_nelbo metric found in log: {path}"
            )
        nelbo = float(val_matches[-1])

    canary_statuses = _CANARY_STATUS_RE.findall(text)
    canary_ok = ("PASS" in canary_statuses) and ("FAIL" not in canary_statuses)
    return nelbo, canary_ok


def expand_log_paths(log_args: Sequence[str]) -> list[Path]:
    """Expand any glob patterns in `--logs` while preserving deterministic order."""
    paths: list[Path] = []
    for arg in log_args:
        if any(ch in arg for ch in ("*", "?", "[")):
            matches = sorted(glob.glob(arg))
            if not matches:
                raise FileNotFoundError(f"Log pattern matched no files: {arg}")
            paths.extend(Path(m) for m in matches)
        else:
            paths.append(Path(arg))
    return paths


def verify_losses(
    losses: Sequence[float],
    target: float,
    alpha: float = 0.01,
) -> dict[str, float | int | bool]:
    """Compute one-sided one-sample t-test for H1: mean(losses) < target."""
    n = len(losses)
    if n < 2:
        raise ValueError(
            f"At least 2 independent runs are required for a one-sample t-test, got n={n}"
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    vals = [float(x) for x in losses]
    if any(not math.isfinite(x) for x in vals):
        raise ValueError(f"Non-finite loss value found in losses: {vals}")

    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    std = math.sqrt(var)
    margin = target - mean

    if std == 0.0:
        if mean < target:
            t_stat = float("-inf")
            p_value = 0.0
        elif mean > target:
            t_stat = float("inf")
            p_value = 1.0
        else:
            t_stat = 0.0
            p_value = 0.5
    else:
        res = stats.ttest_1samp(vals, popmean=target, alternative="less")
        t_stat = float(res.statistic)
        p_value = float(res.pvalue)

    passed = bool(math.isfinite(p_value) and (mean < target) and (p_value < alpha))
    return {
        "n": n,
        "target": float(target),
        "alpha": float(alpha),
        "mean": mean,
        "std": std,
        "margin": margin,
        "t_stat": t_stat,
        "p_value": p_value,
        "passed": passed,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify Diffusion-NanoGPT validation NELBO significance (one-sided t-test)."
    )
    parser.add_argument(
        "--target",
        type=float,
        required=True,
        help="Target validation NELBO threshold (e.g., 3.28).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="Significance level alpha for p < alpha (default: 0.01).",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--losses",
        type=float,
        nargs="+",
        help="Space-separated list of final validation NELBO values.",
    )
    source.add_argument(
        "--logs",
        type=str,
        nargs="+",
        help="Run log file paths (or glob patterns) to parse and verify.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    losses: list[float]
    canary_failures: list[str] = []

    if args.logs is not None:
        try:
            log_paths = expand_log_paths(args.logs)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        losses = []
        for path in log_paths:
            try:
                nelbo, canary_ok = parse_log_file(path)
            except (FileNotFoundError, ValueError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            losses.append(nelbo)
            if not canary_ok:
                canary_failures.append(str(path))
            status_str = "PASS" if canary_ok else "FAIL/MISSING"
            print(f"  log={path}  val_nelbo={nelbo:.6f}  canary={status_str}")

        if canary_failures:
            print(
                f"FAIL: Canary check did not report PASS in {len(canary_failures)} log(s): "
                + ", ".join(canary_failures),
                file=sys.stderr,
            )
            return 1
    else:
        losses = list(args.losses)

    try:
        summary = verify_losses(losses, target=args.target, alpha=args.alpha)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"n            : {summary['n']}")
    print(f"target       : {summary['target']:.6f}")
    print(f"alpha        : {summary['alpha']:.4g}")
    print(f"mean         : {summary['mean']:.6f}")
    print(f"std (ddof=1) : {summary['std']:.6f}")
    print(f"margin       : {summary['margin']:+.6f} (target - mean)")
    print(f"t-stat       : {summary['t_stat']:.6f}")
    print(f"p-value      : {summary['p_value']:.6g}")
    if summary["passed"]:
        print(f"RESULT       : PASS (p < {summary['alpha']:.4g})")
        return 0
    print(f"RESULT       : FAIL (p >= {summary['alpha']:.4g} or mean >= target)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
