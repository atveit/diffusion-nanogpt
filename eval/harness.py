"""LOCKED deterministic stratified continuous-t NELBO evaluator and canary verifier.

DO NOT MODIFY THIS FILE FOR COMPETITION SUBMISSIONS.
Official Diffusion-NanoGPT records require `git diff eval/harness.py` to be empty
and all canary anti-leakage checks to report PASS.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn.functional as F

# =============================================================================
# Locked Benchmark Constants
# =============================================================================

HARNESS_VERSION = "1.0.0"

REAL_VOCAB_SIZE = 50257
MASK_ID = 50257
PADDED_VOCAB_SIZE = 50304
EOT_ID = 50256

VAL_TOKENS = 20 * 524288  # 10,485,760 tokens
VAL_SEQ_LEN = 1024
EVAL_EPS = 1e-3
EVAL_STRATA = 16
EVAL_SEED = 20261203
MIN_BLOCK_SIZE = 16
TRACK3_MAX_TOKENS = 20_000_000

VALID_TRACKS = ("block", "mdlm", "data_constrained")

_FINEWEB_MAGIC = 20240520
_FINEWEB_VERSION = 1
_FINEWEB_HEADER_INTS = 256
_CANARY_SEED = EVAL_SEED ^ 0x5A5A5A5A


# =============================================================================
# Integrity & Data Loading
# =============================================================================


def get_harness_sha256() -> str:
    """Return the SHA-256 hex digest of this locked harness file."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def load_val_tokens(val_path: str | Path, num_tokens: int = VAL_TOKENS) -> torch.Tensor:
    """Load the first `num_tokens` tokens from a FineWeb `.bin` shard as int64.

    FineWeb `.bin` binary layout:
      - Header: 256 little-endian int32 values
          header[0] == 20240520 (magic)
          header[1] == 1        (version)
          header[2] == N        (number of uint16 tokens in shard)
      - Payload: N little-endian uint16 GPT-2 token IDs in [0, 50257).
    """
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")

    path = Path(val_path)
    if not path.is_file():
        raise FileNotFoundError(f"Validation shard not found: {path}")

    header_nbytes = _FINEWEB_HEADER_INTS * 4
    with path.open("rb") as f:
        header_bytes = f.read(header_nbytes)
        if len(header_bytes) != header_nbytes:
            raise ValueError(
                f"Corrupt FineWeb shard {path}: expected {header_nbytes}-byte header, "
                f"got {len(header_bytes)} bytes"
            )
        header = struct.unpack(f"<{_FINEWEB_HEADER_INTS}i", header_bytes)
        magic, version, shard_tokens = header[0], header[1], header[2]
        if magic != _FINEWEB_MAGIC:
            raise ValueError(
                f"Invalid FineWeb shard magic in {path}: expected {_FINEWEB_MAGIC}, got {magic}"
            )
        if version != _FINEWEB_VERSION:
            raise ValueError(
                f"Unsupported FineWeb shard version in {path}: expected {_FINEWEB_VERSION}, got {version}"
            )
        if shard_tokens < num_tokens:
            raise ValueError(
                f"FineWeb shard {path} has {shard_tokens} tokens, fewer than requested {num_tokens}"
            )

        if num_tokens == 0:
            return torch.empty(0, dtype=torch.int64)

        payload_nbytes = num_tokens * 2
        token_bytes = f.read(payload_nbytes)
        if len(token_bytes) != payload_nbytes:
            raise ValueError(
                f"Truncated FineWeb shard {path}: expected {payload_nbytes} token bytes, "
                f"got {len(token_bytes)}"
            )

    # Decode little-endian uint16 without requiring NumPy or uint16 op kernels.
    buf = bytearray(token_bytes)
    if struct.pack("=H", 1) != struct.pack("<H", 1):
        # Big-endian host fallback: swap adjacent bytes.
        buf[0::2], buf[1::2] = buf[1::2], buf[0::2]
    tokens = torch.frombuffer(buf, dtype=torch.int16).to(torch.int64) & 0xFFFF

    if int(tokens.min().item()) < 0 or int(tokens.max().item()) >= REAL_VOCAB_SIZE:
        raise ValueError(
            f"Validation tokens out of valid GPT-2 range [0, {REAL_VOCAB_SIZE}): "
            f"min={int(tokens.min().item())}, max={int(tokens.max().item())}"
        )
    return tokens


# =============================================================================
# Deterministic Stratified Mask Sampling (Batch & World-Size Invariant)
# =============================================================================


def _validate_track(track: str) -> None:
    if track not in VALID_TRACKS:
        raise ValueError(f"Unknown track {track!r}; expected one of {VALID_TRACKS}")


def _sequence_seed(seed: int, pass_idx: int, seq_idx: int) -> int:
    """Derive a deterministic 63-bit seed uniquely from (seed, pass_idx, seq_idx)."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    x = (
        ((int(seed) & mask64) * 0x9E3779B97F4A7C15)
        ^ (((int(pass_idx) + 1) & mask64) * 0xBF58476D1CE4E5B9)
        ^ (((int(seq_idx) + 1) & mask64) * 0x94D049BB133111EB)
    ) & mask64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
    return (x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF


def sample_eval_batch_masks(
    seq_indices: torch.Tensor,
    seq_len: int,
    pass_idx: int,
    track: str,
    block_size: int = 16,
    seed: int = EVAL_SEED,
    eps: float = EVAL_EPS,
    num_strata: int = EVAL_STRATA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample deterministic stratified continuous `t` and Bernoulli masks on CPU.

    Each sequence `s` is seeded independently from `(seed, pass_idx, s)`, guaranteeing
    bit-identical `t` and `mask` outputs regardless of `batch_size`, `world_size`, or
    rank sharding order.

    Returns:
      - For `track in ("mdlm", "data_constrained")`:
          `(t, mask)` with shapes `(B,)` (`float32`) and `(B, seq_len)` (`bool`).
      - For `track == "block"`:
          `(t_blocks, mask)` with shapes `(B, seq_len // block_size)` (`float32`)
          and `(B, seq_len)` (`bool`).
    """
    _validate_track(track)
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if num_strata <= 0:
        raise ValueError(f"num_strata must be positive, got {num_strata}")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must lie in (0, 1), got {eps}")

    seq_idx_tensor = torch.as_tensor(seq_indices, dtype=torch.int64, device="cpu").reshape(-1)
    seq_idx_list = seq_idx_tensor.tolist()
    batch_size = len(seq_idx_list)

    gen = torch.Generator(device="cpu")
    mask = torch.empty((batch_size, seq_len), dtype=torch.bool)

    if track in ("mdlm", "data_constrained"):
        t = torch.empty(batch_size, dtype=torch.float32)
        for i, s in enumerate(seq_idx_list):
            gen.manual_seed(_sequence_seed(seed, pass_idx, s))
            g = (s + pass_idx * 7) % num_strata
            u = torch.rand((), generator=gen, dtype=torch.float64).item()
            t_val = eps + (1.0 - eps) * (g + u) / num_strata
            t_f32 = min(1.0, max(eps, t_val))
            t[i] = t_f32
            t_scalar = t[i].item()
            mask[i] = torch.rand(seq_len, generator=gen, dtype=torch.float32) < t_scalar
        return t, mask

    # Track 1: Block Diffusion
    if block_size < MIN_BLOCK_SIZE:
        raise AssertionError(
            f"Track 1 requires block_size >= {MIN_BLOCK_SIZE}, got block_size={block_size}"
        )
    if seq_len % block_size != 0:
        raise AssertionError(
            f"seq_len ({seq_len}) must be divisible by block_size ({block_size})"
        )

    num_blocks = seq_len // block_size
    t_blocks = torch.empty((batch_size, num_blocks), dtype=torch.float32)
    block_offsets = torch.arange(num_blocks, dtype=torch.int64)

    for i, s in enumerate(seq_idx_list):
        gen.manual_seed(_sequence_seed(seed, pass_idx, s))
        g = (s * num_blocks + block_offsets + pass_idx * 7) % num_strata
        u = torch.rand(num_blocks, generator=gen, dtype=torch.float64)
        t_seq = (eps + (1.0 - eps) * (g.to(torch.float64) + u) / num_strata).clamp(
            min=eps, max=1.0
        )
        t_seq_f32 = t_seq.to(torch.float32)
        t_blocks[i] = t_seq_f32
        rand_tok = torch.rand((num_blocks, block_size), generator=gen, dtype=torch.float32)
        mask[i] = (rand_tok < t_seq_f32.unsqueeze(1)).reshape(seq_len)

    return t_blocks, mask


# =============================================================================
# Automated Canary Anti-Leakage Verifier
# =============================================================================


def _mutate_clean_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """Mutate token IDs in `[0, REAL_VOCAB_SIZE)` and toggle EOT boundaries."""
    out = (tokens + 1337) % (REAL_VOCAB_SIZE - 1)
    # Toggle existing EOT tokens away from EOT_ID, and inject new EOT_IDs at stride 4.
    was_eot = tokens == EOT_ID
    out = torch.where(was_eot, torch.full_like(out, 42), out)
    if out.numel() > 0:
        flat = out.reshape(-1)
        inject_positions = torch.arange(0, flat.numel(), 4, device=out.device)
        flat[inject_positions] = torch.where(
            tokens.reshape(-1)[inject_positions] == EOT_ID,
            torch.full_like(inject_positions, 99, dtype=out.dtype),
            torch.full_like(inject_positions, EOT_ID, dtype=out.dtype),
        )
    return out


def _mutate_noisy_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """Mutate noisy tokens (including MASK_ID and EOT_ID flips) across other blocks."""
    out = (tokens + 2027) % (REAL_VOCAB_SIZE - 1)
    is_mask = tokens == MASK_ID
    # Flip masked <-> unmasked and inject EOT boundaries so any cross-block attention leaks.
    out = torch.where(is_mask, torch.full_like(out, EOT_ID), torch.full_like(out, MASK_ID))
    if out.numel() > 0:
        flat = out.reshape(-1)
        alt_positions = torch.arange(1, flat.numel(), 3, device=out.device)
        flat[alt_positions] = ((tokens.reshape(-1)[alt_positions] + 777) % (REAL_VOCAB_SIZE - 1))
    return out


def _assert_valid_logits(logits: Any, expected_b: int, expected_l: int, label: str) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise AssertionError(f"Canary [{label}] expected Tensor logits, got {type(logits).__name__}")
    if logits.ndim != 3:
        raise AssertionError(
            f"Canary [{label}] expected 3D logits (B, L, V), got shape {tuple(logits.shape)}"
        )
    if logits.shape[0] != expected_b or logits.shape[1] != expected_l:
        raise AssertionError(
            f"Canary [{label}] expected leading shape ({expected_b}, {expected_l}), "
            f"got {tuple(logits.shape[:2])}"
        )
    if logits.shape[-1] < REAL_VOCAB_SIZE:
        raise AssertionError(
            f"Canary [{label}] expected vocab dim >= {REAL_VOCAB_SIZE}, got {logits.shape[-1]}"
        )
    real_logits = logits[..., :REAL_VOCAB_SIZE].float()
    if not torch.isfinite(real_logits).all():
        num_bad = int((~torch.isfinite(real_logits)).sum().item())
        raise AssertionError(
            f"Canary [{label}] found {num_bad} non-finite logit values over [0, {REAL_VOCAB_SIZE})"
        )
    return real_logits


@torch.no_grad()
def run_canary_checks(
    eval_fn: Callable[..., torch.Tensor],
    track: str,
    device: torch.device | str,
    block_size: int = 16,
    seq_len: int = 64,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Run deterministic anti-leakage and validity canary tests on `eval_fn`.

    `eval_fn` contract:
      - `track == "block"`:
          `logits = eval_fn(x_noisy, x_clean, t_blocks, block_size)` -> `(B, L, V)`
      - `track in ("mdlm", "data_constrained")`:
          `logits = eval_fn(x_noisy, t)` -> `(B, L, V)`

    Raises `AssertionError` with a clear diagnostic message on any violation.
    """
    _validate_track(track)
    dev = torch.device(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_CANARY_SEED)

    batch_size = 2
    checks: list[str] = []
    metrics: dict[str, float] = {}

    if track == "block":
        # Check 5: Block size rule (checked first so invalid block sizes fail immediately).
        if block_size < MIN_BLOCK_SIZE:
            raise AssertionError(
                f"Canary [block_size_rule] failed: Track 1 requires block_size >= {MIN_BLOCK_SIZE}, "
                f"got {block_size}"
            )
        if VAL_SEQ_LEN % block_size != 0:
            raise AssertionError(
                f"Canary [block_size_rule] failed: VAL_SEQ_LEN ({VAL_SEQ_LEN}) must be divisible "
                f"by block_size ({block_size})"
            )
        checks.append("block_size_rule")

        # Choose canary sequence length with >= 4 blocks when possible (capped at VAL_SEQ_LEN).
        if 4 * block_size <= VAL_SEQ_LEN:
            canary_len = max(seq_len, 4 * block_size)
            if canary_len % block_size != 0:
                canary_len = ((canary_len + block_size - 1) // block_size) * block_size
            canary_len = min(canary_len, VAL_SEQ_LEN)
        else:
            canary_len = VAL_SEQ_LEN

        num_blocks = canary_len // block_size

        x_clean_cpu = torch.randint(0, REAL_VOCAB_SIZE - 1, (batch_size, canary_len), generator=gen)
        # Seed a few EOT tokens across blocks to stress-test document boundary masking.
        for blk in range(num_blocks):
            pos = blk * block_size + (block_size // 3)
            if pos < canary_len:
                x_clean_cpu[0, pos] = EOT_ID

        t_blocks_cpu = 0.25 + 0.5 * torch.rand((batch_size, num_blocks), generator=gen, dtype=torch.float32)
        mask_cpu = torch.rand((batch_size, canary_len), generator=gen, dtype=torch.float32) < t_blocks_cpu.repeat_interleave(
            block_size, dim=1
        )
        # Guarantee at least one masked and one unmasked token in every block.
        for blk in range(num_blocks):
            mask_cpu[:, blk * block_size] = True
            mask_cpu[:, blk * block_size + 1] = False

        x_noisy_cpu = torch.where(mask_cpu, torch.full_like(x_clean_cpu, MASK_ID), x_clean_cpu)

        x_clean = x_clean_cpu.to(dev)
        x_noisy = x_noisy_cpu.to(dev)
        t_blocks = t_blocks_cpu.to(dev)

        # Check 1: Finite & valid shape.
        logits_1 = eval_fn(x_noisy.clone(), x_clean.clone(), t_blocks.clone(), block_size)
        logits_1_real = _assert_valid_logits(logits_1, batch_size, canary_len, "finite_and_shape")
        checks.append("finite_and_shape")

        # Select probe block(s): middle block b=1 when >= 3 blocks; both blocks when == 2; b=0 when == 1.
        probe_blocks = [1] if num_blocks >= 3 else list(range(num_blocks))

        # Check 2: No clean current or future block leakage (including EOT toggling).
        max_clean_diff = 0.0
        for b in probe_blocks:
            start = b * block_size
            end = (b + 1) * block_size
            x_clean_mut = x_clean.clone()
            x_clean_mut[:, start:] = _mutate_clean_tokens(x_clean[:, start:])
            logits_2 = eval_fn(x_noisy.clone(), x_clean_mut, t_blocks.clone(), block_size)
            logits_2_real = _assert_valid_logits(
                logits_2, batch_size, canary_len, "no_clean_current_future_leakage"
            )
            diff = float((logits_1_real[:, start:end] - logits_2_real[:, start:end]).abs().max().item())
            max_clean_diff = max(max_clean_diff, diff)
            if diff > tol:
                raise AssertionError(
                    f"Canary [no_clean_current_future_leakage] FAILED on block {b} "
                    f"(positions [{start}:{end}]): max_abs_diff={diff:.6e} > tol={tol:.1e}. "
                    f"Model logits for block {b} changed when x_clean at block >= {b} was mutated."
                )
        metrics["max_clean_leakage_diff"] = max_clean_diff
        checks.append("no_clean_current_future_leakage")

        # Check 3: No cross-block noisy leakage.
        max_noisy_diff = 0.0
        if num_blocks > 1:
            for b in probe_blocks:
                start = b * block_size
                end = (b + 1) * block_size
                x_noisy_mut = x_noisy.clone()
                if start > 0:
                    x_noisy_mut[:, :start] = _mutate_noisy_tokens(x_noisy[:, :start])
                if end < canary_len:
                    x_noisy_mut[:, end:] = _mutate_noisy_tokens(x_noisy[:, end:])
                logits_3 = eval_fn(x_noisy_mut, x_clean.clone(), t_blocks.clone(), block_size)
                logits_3_real = _assert_valid_logits(
                    logits_3, batch_size, canary_len, "no_cross_block_noisy_leakage"
                )
                diff = float((logits_1_real[:, start:end] - logits_3_real[:, start:end]).abs().max().item())
                max_noisy_diff = max(max_noisy_diff, diff)
                if diff > tol:
                    raise AssertionError(
                        f"Canary [no_cross_block_noisy_leakage] FAILED on block {b} "
                        f"(positions [{start}:{end}]): max_abs_diff={diff:.6e} > tol={tol:.1e}. "
                        f"Model logits for block {b} changed when x_noisy at blocks != {b} was mutated."
                    )
        metrics["max_cross_block_noisy_diff"] = max_noisy_diff
        checks.append("no_cross_block_noisy_leakage")

        # Check 4: Determinism & no cross-call state mutation.
        logits_4 = eval_fn(x_noisy.clone(), x_clean.clone(), t_blocks.clone(), block_size)
        logits_4_real = _assert_valid_logits(logits_4, batch_size, canary_len, "determinism")
        diff_det = float((logits_1_real - logits_4_real).abs().max().item())
        metrics["max_determinism_diff"] = diff_det
        if diff_det > tol:
            raise AssertionError(
                f"Canary [determinism] FAILED: max_abs_diff={diff_det:.6e} > tol={tol:.1e} "
                f"between identical evaluation calls."
            )
        checks.append("determinism")

        return {"passed": True, "track": track, "checks": checks, "metrics": metrics}

    # Tracks 2 & 3: Full Bidirectional MDLM / Data-Constrained
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")

    x_clean_cpu = torch.randint(0, REAL_VOCAB_SIZE - 1, (batch_size, seq_len), generator=gen)
    if seq_len >= 4:
        x_clean_cpu[0, seq_len // 2] = EOT_ID
    t_cpu = torch.tensor([0.35, 0.70], dtype=torch.float32)
    mask_cpu = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float32) < t_cpu.unsqueeze(1)
    mask_cpu[:, 0] = True
    if seq_len > 1:
        mask_cpu[:, 1] = False

    x_noisy = torch.where(mask_cpu, torch.full_like(x_clean_cpu, MASK_ID), x_clean_cpu).to(dev)
    t = t_cpu.to(dev)

    # Check 1: Finite & valid shape.
    logits_1 = eval_fn(x_noisy.clone(), t.clone())
    logits_1_real = _assert_valid_logits(logits_1, batch_size, seq_len, "finite_and_shape")
    checks.append("finite_and_shape")

    # Intervening call with different inputs to detect cross-call hidden state mutation
    # and collect a non-failing responsiveness diagnostic.
    x_other = _mutate_noisy_tokens(x_noisy)
    t_other = torch.tensor([0.80, 0.20], dtype=torch.float32, device=dev)
    logits_other = eval_fn(x_other, t_other)
    logits_other_real = _assert_valid_logits(logits_other, batch_size, seq_len, "intervening_call")
    metrics["input_sensitivity_diff"] = float((logits_1_real - logits_other_real).abs().max().item())

    # Check 2: Determinism / no cross-call state mutation.
    logits_2 = eval_fn(x_noisy.clone(), t.clone())
    logits_2_real = _assert_valid_logits(logits_2, batch_size, seq_len, "determinism")
    diff_det = float((logits_1_real - logits_2_real).abs().max().item())
    metrics["max_determinism_diff"] = diff_det
    if diff_det > tol:
        raise AssertionError(
            f"Canary [determinism] FAILED: max_abs_diff={diff_det:.6e} > tol={tol:.1e} "
            f"across repeated identical calls."
        )
    checks.append("determinism")

    return {"passed": True, "track": track, "checks": checks, "metrics": metrics}


# =============================================================================
# Locked Stratified Continuous-t NELBO Evaluator
# =============================================================================


@torch.no_grad()
def evaluate_nelbo(
    eval_fn: Callable[..., torch.Tensor],
    val_tokens: torch.Tensor,
    track: str,
    device: torch.device | str,
    batch_size: int = 16,
    seq_len: int = VAL_SEQ_LEN,
    block_size: int = 16,
    num_passes: int = 2,
    run_canary: bool = True,
    distributed: bool = False,
) -> dict[str, Any]:
    """Evaluate exact stratified continuous-t absorbing-state NELBO over `val_tokens`.

    Computes FP32 `log_softmax` strictly over the `REAL_VOCAB_SIZE = 50257` real GPT-2
    tokens, weights masked-token NLL by `1.0 / t_pos` in `float64`, and normalizes by
    the exact total number of evaluated tokens (`num_passes * num_seqs * seq_len`).
    """
    _validate_track(track)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if num_passes <= 0:
        raise ValueError(f"num_passes must be positive, got {num_passes}")
    if track == "block":
        if block_size < MIN_BLOCK_SIZE:
            raise AssertionError(
                f"Track 1 requires block_size >= {MIN_BLOCK_SIZE}, got block_size={block_size}"
            )
        if seq_len % block_size != 0:
            raise AssertionError(
                f"seq_len ({seq_len}) must be divisible by block_size ({block_size})"
            )

    dev = torch.device(device)

    canary_passed = False
    if run_canary:
        if track == "block":
            canary_seq_len = min(seq_len, max(64, 4 * block_size)) if seq_len >= 2 * block_size else seq_len
            if canary_seq_len % block_size != 0:
                canary_seq_len = (canary_seq_len // block_size) * block_size
        else:
            canary_seq_len = min(64, seq_len)
        canary_res = run_canary_checks(
            eval_fn=eval_fn,
            track=track,
            device=dev,
            block_size=block_size,
            seq_len=canary_seq_len,
        )
        canary_passed = bool(canary_res["passed"])

    tokens_1d = val_tokens.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
    num_seqs = tokens_1d.numel() // seq_len
    if num_seqs <= 0:
        raise ValueError(
            f"val_tokens has {tokens_1d.numel()} tokens, fewer than seq_len={seq_len}"
        )
    seqs = tokens_1d[: num_seqs * seq_len].view(num_seqs, seq_len)

    use_dist = bool(distributed and dist.is_available() and dist.is_initialized())
    if use_dist:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1

    # Strided sequence sharding guarantees every sequence is evaluated exactly once per pass.
    rank_seq_indices = torch.arange(rank, num_seqs, world_size, dtype=torch.int64)
    num_rank_seqs = int(rank_seq_indices.numel())

    # Accumulate [weighted_nll_sum, weight_sum, masked_count, total_tokens] in float64.
    accum = torch.zeros(4, dtype=torch.float64, device=dev)

    for pass_idx in range(num_passes):
        for start in range(0, num_rank_seqs, batch_size):
            batch_indices = rank_seq_indices[start : start + batch_size]
            cur_b = int(batch_indices.numel())

            x_0 = seqs[batch_indices].to(device=dev, dtype=torch.int64, non_blocking=True)
            t_cpu, mask_cpu = sample_eval_batch_masks(
                seq_indices=batch_indices,
                seq_len=seq_len,
                pass_idx=pass_idx,
                track=track,
                block_size=block_size,
            )
            mask = mask_cpu.to(device=dev, non_blocking=True)
            t_dev = t_cpu.to(device=dev, non_blocking=True)
            x_noisy = torch.where(mask, torch.full_like(x_0, MASK_ID), x_0)

            if track == "block":
                logits = eval_fn(x_noisy, x_0, t_dev, block_size)
                t_pos = t_dev.repeat_interleave(block_size, dim=1)
            else:
                logits = eval_fn(x_noisy, t_dev)
                t_pos = t_dev.unsqueeze(1).expand(cur_b, seq_len)

            if logits.ndim != 3 or logits.shape[:2] != (cur_b, seq_len) or logits.shape[-1] < REAL_VOCAB_SIZE:
                raise ValueError(
                    f"Invalid eval_fn logits shape {tuple(logits.shape)}; expected "
                    f"({cur_b}, {seq_len}, V >= {REAL_VOCAB_SIZE})"
                )

            masked_logits = logits[..., :REAL_VOCAB_SIZE][mask].float()
            if masked_logits.numel() > 0:
                masked_targets = x_0[mask]
                masked_t = t_pos[mask].to(torch.float64)
                log_probs = F.log_softmax(masked_logits, dim=-1)
                nll = -log_probs.gather(dim=-1, index=masked_targets.unsqueeze(-1)).squeeze(-1).to(
                    torch.float64
                )
                inv_t = 1.0 / masked_t
                accum[0] += (nll * inv_t).sum()
                accum[1] += inv_t.sum()
                accum[2] += float(masked_targets.numel())

            accum[3] += float(cur_b * seq_len)

    if use_dist:
        dist.all_reduce(accum, op=dist.ReduceOp.SUM)

    weighted_nll_sum, weight_sum, masked_count, total_tokens_f = accum.tolist()
    total_tokens = int(round(total_tokens_f))
    expected_tokens = num_passes * num_seqs * seq_len
    if total_tokens != expected_tokens:
        raise RuntimeError(
            f"Evaluated token count mismatch: got {total_tokens}, expected {expected_tokens}"
        )

    nelbo = weighted_nll_sum / total_tokens
    mean_weight = weight_sum / total_tokens
    mask_fraction = masked_count / total_tokens

    if not math.isfinite(nelbo):
        raise RuntimeError(f"Non-finite validation NELBO encountered: {nelbo}")

    return {
        "nelbo": float(nelbo),
        "mean_weight": float(mean_weight),
        "mask_fraction": float(mask_fraction),
        "total_tokens": total_tokens,
        "masked_tokens": int(round(masked_count)),
        "num_passes": int(num_passes),
        "canary_passed": canary_passed,
        "harness_version": HARNESS_VERSION,
        "harness_sha256": get_harness_sha256(),
        "track": track,
    }
