"""Bidirectional MDLM and leak-free vectorized BD3-LM attention masks."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import (
        BlockMask,
        create_block_mask,
        flex_attention,
    )

    HAS_FLEX_ATTENTION = True
except Exception:  # pragma: no cover - optional on older PyTorch builds
    BlockMask = Any  # type: ignore[misc, assignment]
    create_block_mask = None  # type: ignore[assignment]
    flex_attention = None  # type: ignore[assignment]
    HAS_FLEX_ATTENTION = False

# Cache static BD3-LM masks by (seq_len, block_size, device_str) to avoid per-step allocation.
_BD3_MASK_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}
_BD3_FLEX_CACHE: dict[tuple[int, int, str], Any] = {}


def build_mdlm_attn_mask(
    doc_ids: torch.Tensor | None,
    seq_len: int,
    device: torch.device | str,
) -> torch.Tensor | None:
    """Build a bidirectional document-masked attention mask for MDLM.

    Args:
        doc_ids: Optional integer tensor of shape `(B, L)` or `(L,)` assigning each
            token to its document. If `None`, returns `None` for full bidirectional
            attention (fastest path in SDPA).
        seq_len: Sequence length `L`.
        device: Target device for the returned mask.

    Returns:
        `None` when `doc_ids is None`, otherwise a boolean tensor of shape
        `(B, 1, L, L)` where `True` indicates allowed attention.
    """
    if doc_ids is None:
        return None
    if doc_ids.ndim == 1:
        doc_ids = doc_ids.unsqueeze(0)
    if doc_ids.ndim != 2 or doc_ids.size(1) != seq_len:
        raise ValueError(
            f"Expected doc_ids of shape (B, {seq_len}), got {tuple(doc_ids.shape)}"
        )
    doc_ids = doc_ids.to(device=device)
    # Every token shares its own doc_id, so the diagonal is always True (no empty rows).
    mask = doc_ids[:, :, None] == doc_ids[:, None, :]
    return mask.unsqueeze(1)


def build_block_diffusion_mask(
    seq_len: int,
    block_size: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Build the exact vectorized BD3-LM boolean attention mask of shape `(2L, 2L)`.

    The concatenated sequence is `[x_noisy, x_clean]` of length `2 * seq_len`:
      - Positions `0 .. L-1` are `x_noisy` with block index `b_i = i // block_size`.
      - Positions `L .. 2L-1` are `x_clean` with block index `b_j = (j - L) // block_size`.

    Attention rules (`True` = attend, `False` = masked out):
      1. Noisy query `i < L` attends to noisy key `j < L` iff `b_i == b_j`
         (bidirectional within noisy block `b_i`).
      2. Noisy query `i < L` attends to clean key `j >= L` iff `b_j < b_i`
         (strictly earlier clean prefix blocks only).
      3. Clean query `i >= L` NEVER attends to noisy keys `j < L`.
      4. Clean query `i >= L` attends to clean key `j >= L` iff `b_j <= b_i`
         (block-causal clean stream).

    By induction across Transformer layers, predictions for noisy block `b`
    depend ONLY on `x_noisy[block b]` and `x_clean[blocks < b]`, guaranteeing
    strict 0.0 leakage from `x_clean[blocks >= b]` and `x_noisy[blocks != b]`.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if seq_len <= 0 or seq_len % block_size != 0:
        raise ValueError(
            f"seq_len ({seq_len}) must be positive and divisible by block_size ({block_size})"
        )

    dev = torch.device(device)
    idx = torch.arange(seq_len, device=dev)
    block_idx = idx // block_size  # (L,)

    bq = block_idx[:, None]  # (L, 1)
    bk = block_idx[None, :]  # (1, L)

    noisy_to_noisy = bq == bk
    noisy_to_clean = bk < bq
    clean_to_noisy = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=dev)
    clean_to_clean = bk <= bq

    top = torch.cat([noisy_to_noisy, noisy_to_clean], dim=1)
    bottom = torch.cat([clean_to_noisy, clean_to_clean], dim=1)
    return torch.cat([top, bottom], dim=0)


def get_block_diffusion_mask(
    seq_len: int,
    block_size: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Return a cached `(2L, 2L)` BD3-LM boolean attention mask on `device`."""
    dev = torch.device(device)
    key = (seq_len, block_size, str(dev))
    mask = _BD3_MASK_CACHE.get(key)
    if mask is None:
        mask = build_block_diffusion_mask(seq_len, block_size, dev)
        _BD3_MASK_CACHE[key] = mask
    return mask


def build_mdlm_flex_block_mask(
    doc_ids: torch.Tensor,
    seq_len: int,
    device: torch.device | str,
) -> Any:
    """Build a `flex_attention` `BlockMask` for bidirectional document-masked MDLM."""
    if not HAS_FLEX_ATTENTION or create_block_mask is None:
        return None
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    if doc_ids.ndim == 1:
        doc_ids = doc_ids.unsqueeze(0)
    doc_ids = doc_ids.to(device=dev)
    bsz = doc_ids.size(0)

    def mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor) -> torch.Tensor:
        return doc_ids[b, q_idx] == doc_ids[b, kv_idx]

    return create_block_mask(
        mask_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=dev
    )


def get_block_diffusion_flex_block_mask(
    seq_len: int,
    block_size: int,
    device: torch.device | str,
) -> Any:
    """Build and cache a `flex_attention` `BlockMask` for vectorized BD3-LM on CUDA."""
    if not HAS_FLEX_ATTENTION or create_block_mask is None:
        return None
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    key = (seq_len, block_size, str(dev))
    cached = _BD3_FLEX_CACHE.get(key)
    if cached is not None:
        return cached

    L = seq_len
    B_sz = block_size

    def bd3_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        q_is_clean = q_idx >= L
        k_is_clean = kv_idx >= L
        q_block = torch.where(q_is_clean, q_idx - L, q_idx) // B_sz
        k_block = torch.where(k_is_clean, kv_idx - L, kv_idx) // B_sz

        noisy_to_noisy = (~q_is_clean) & (~k_is_clean) & (q_block == k_block)
        noisy_to_clean = (~q_is_clean) & k_is_clean & (k_block < q_block)
        clean_to_clean = q_is_clean & k_is_clean & (k_block <= q_block)
        return noisy_to_noisy | noisy_to_clean | clean_to_clean

    block_mask = create_block_mask(
        bd3_mask_mod, B=None, H=None, Q_LEN=2 * L, KV_LEN=2 * L, device=dev
    )
    _BD3_FLEX_CACHE[key] = block_mask
    return block_mask


def run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    flex_block_mask: Any = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Run bidirectional/BD3-LM attention via FlexAttention (when enabled on CUDA) or SDPA.

    Inputs `q`, `k`, `v` have shape `(B, H, T, D)`. Returns `(B, H, T, D)`.
    """
    if flex_block_mask is not None and HAS_FLEX_ATTENTION and flex_attention is not None and q.is_cuda:
        return flex_attention(q, k, v, block_mask=flex_block_mask, scale=scale)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, is_causal=False, scale=scale
    )
