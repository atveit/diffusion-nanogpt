"""Inference samplers for Full MDLM parallel unmasking and Block Diffusion."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from .model import DiffusionGPT, EVAL_EPS, MASK_ID, REAL_VOCAB_SIZE


def _sample_from_logits(
    logits: Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample token IDs and their selection probabilities from `(B, T, V)` logits."""
    real_logits = logits[..., :REAL_VOCAB_SIZE].float()
    if temperature <= 0.0:
        probs = F.softmax(real_logits, dim=-1)
        conf, tokens = probs.max(dim=-1)
        return tokens, conf

    scaled = real_logits / temperature
    if top_k is not None and 0 < top_k < scaled.size(-1):
        topk_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = topk_vals[..., -1:]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    bsz, length, vocab = probs.shape
    tokens = torch.multinomial(probs.reshape(-1, vocab), num_samples=1).view(bsz, length)
    conf = probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return tokens, conf


@torch.no_grad()
def sample_mdlm_parallel(
    model: DiffusionGPT,
    seq_len: int,
    num_steps: int = 32,
    batch_size: int = 1,
    temperature: float = 1.0,
    top_k: int | None = None,
    prompt: Tensor | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Confidence-based top-m parallel unmasking sampler for Full MDLM.

    Starts from all `[MASK]` tokens (optionally preserving a clean `prompt` prefix),
    and over `num_steps` denoiser passes unmasks the highest-confidence positions until
    all tokens lie in the real GPT-2 vocabulary `[0, 50256]`.
    """
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    dev = torch.device(device) if device is not None else next(model.parameters()).device

    was_training = model.training
    model.eval()
    try:
        x = torch.full((batch_size, seq_len), MASK_ID, dtype=torch.long, device=dev)
        if prompt is not None:
            p = prompt.to(device=dev, dtype=torch.long)
            if p.ndim == 1:
                p = p.unsqueeze(0).expand(batch_size, -1)
            if p.size(0) != batch_size or p.size(1) > seq_len:
                raise ValueError(
                    f"Prompt shape {tuple(p.shape)} incompatible with (batch_size={batch_size}, seq_len={seq_len})"
                )
            x[:, : p.size(1)] = p

        for step in range(num_steps):
            is_masked = x == MASK_ID
            if not bool(is_masked.any()):
                break

            t = is_masked.float().mean(dim=-1).clamp(min=EVAL_EPS, max=1.0)
            logits = model.forward_eval_mdlm(x, t)
            pred_tokens, conf = _sample_from_logits(logits, temperature=temperature, top_k=top_k)

            steps_left = num_steps - step
            for b in range(batch_size):
                masked_idx = is_masked[b].nonzero(as_tuple=False).squeeze(-1)
                remaining = int(masked_idx.numel())
                if remaining == 0:
                    continue
                if steps_left == 1:
                    k_unmask = remaining
                else:
                    k_unmask = min(remaining, max(1, math.ceil(remaining / steps_left)))
                masked_conf = conf[b, masked_idx]
                top_local = torch.topk(masked_conf, k=k_unmask, largest=True).indices
                chosen = masked_idx[top_local]
                x[b, chosen] = pred_tokens[b, chosen]

        return x
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def sample_block_diffusion(
    model: DiffusionGPT,
    num_blocks: int,
    block_size: int = 16,
    steps_per_block: int = 8,
    batch_size: int = 1,
    temperature: float = 1.0,
    top_k: int | None = None,
    prompt_blocks: Tensor | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Block-by-block diffusion sampler conditioning each block on clean earlier blocks.

    Generates `num_blocks * block_size` tokens by iteratively unmasking each block
    with `steps_per_block` confidence-based parallel steps, then committing the clean
    block as prefix context for subsequent blocks.
    """
    if num_blocks <= 0 or block_size <= 0 or steps_per_block <= 0:
        raise ValueError("num_blocks, block_size, and steps_per_block must all be positive")
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    total_len = num_blocks * block_size

    was_training = model.training
    model.eval()
    try:
        x_clean = torch.zeros((batch_size, total_len), dtype=torch.long, device=dev)
        x_noisy = torch.full((batch_size, total_len), MASK_ID, dtype=torch.long, device=dev)

        start_block = 0
        if prompt_blocks is not None:
            p = prompt_blocks.to(device=dev, dtype=torch.long)
            if p.ndim == 1:
                p = p.unsqueeze(0).expand(batch_size, -1)
            if p.size(0) != batch_size or p.size(1) % block_size != 0 or p.size(1) > total_len:
                raise ValueError(
                    f"prompt_blocks shape {tuple(p.shape)} must have length divisible by block_size={block_size} and <= {total_len}"
                )
            x_clean[:, : p.size(1)] = p
            x_noisy[:, : p.size(1)] = p
            start_block = p.size(1) // block_size

        for blk in range(start_block, num_blocks):
            b_start = blk * block_size
            b_end = (blk + 1) * block_size
            x_noisy[:, b_start:b_end] = MASK_ID

            for step in range(steps_per_block):
                block_view = x_noisy[:, b_start:b_end]
                is_masked = block_view == MASK_ID
                if not bool(is_masked.any()):
                    break

                # Current prefix length covers clean blocks < blk and noisy block blk.
                t_blocks = torch.full(
                    (batch_size, blk + 1), EVAL_EPS, dtype=torch.float32, device=dev
                )
                t_blocks[:, blk] = is_masked.float().mean(dim=-1).clamp(min=EVAL_EPS, max=1.0)

                logits = model.forward_eval_block(
                    x_noisy[:, :b_end],
                    x_clean[:, :b_end],
                    t_blocks,
                    block_size=block_size,
                )
                block_logits = logits[:, b_start:b_end, :]
                pred_tokens, conf = _sample_from_logits(
                    block_logits, temperature=temperature, top_k=top_k
                )

                steps_left = steps_per_block - step
                for b in range(batch_size):
                    masked_idx = is_masked[b].nonzero(as_tuple=False).squeeze(-1)
                    remaining = int(masked_idx.numel())
                    if remaining == 0:
                        continue
                    if steps_left == 1:
                        k_unmask = remaining
                    else:
                        k_unmask = min(remaining, max(1, math.ceil(remaining / steps_left)))
                    masked_conf = conf[b, masked_idx]
                    top_local = torch.topk(masked_conf, k=k_unmask, largest=True).indices
                    chosen = masked_idx[top_local]
                    x_noisy[b, b_start + chosen] = pred_tokens[b, chosen]

            # Commit finalized block into the clean prefix stream.
            x_clean[:, b_start:b_end] = x_noisy[:, b_start:b_end]

        return x_clean
    finally:
        if was_training:
            model.train()
