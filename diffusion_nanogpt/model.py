"""Modernized Diffusion-NanoGPT Transformer supporting MDLM and Block Diffusion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .attention import (
    build_mdlm_attn_mask,
    build_mdlm_flex_block_mask,
    get_block_diffusion_flex_block_mask,
    get_block_diffusion_mask,
    run_attention,
)

REAL_VOCAB_SIZE = 50257
MASK_ID = 50257
PADDED_VOCAB_SIZE = 50304
EVAL_EPS = 1e-3


@dataclass
class DiffusionConfig:
    """Configuration for `DiffusionGPT` (default matches GPT-2 Small / modded-nanogpt)."""

    vocab_size: int = PADDED_VOCAB_SIZE
    real_vocab_size: int = REAL_VOCAB_SIZE
    mask_id: int = MASK_ID
    num_layers: int = 12
    model_dim: int = 768
    num_heads: int = 6
    head_dim: int = 128
    logit_softcap: float = 15.0
    use_unet_skips: bool = True
    use_value_embeds: bool = True
    use_time_cond: bool = False
    use_flex_attention: bool = False
    attn_scale: float | None = None

    def __post_init__(self) -> None:
        if self.num_heads * self.head_dim != self.model_dim:
            raise ValueError(
                f"num_heads ({self.num_heads}) * head_dim ({self.head_dim}) "
                f"must equal model_dim ({self.model_dim})"
            )
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for half-truncated RoPE")
        if self.vocab_size < self.real_vocab_size:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be >= real_vocab_size ({self.real_vocab_size})"
            )
        if not (0 <= self.mask_id < self.vocab_size):
            raise ValueError(f"mask_id ({self.mask_id}) must be in [0, {self.vocab_size})")


class RMSNorm(nn.Module):
    """RMSNorm with learnable per-channel gains."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))


class CastLinear(nn.Linear):
    """Bias-free linear layer that casts weights to the input activation dtype."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        bias = self.bias.type_as(x) if self.bias is not None else None
        return F.linear(x, self.weight.type_as(x), bias)


class Rotary(nn.Module):
    """Half-truncated RoPE supporting explicit position indices.

    Accepting explicit `positions` is essential for vectorized BD3-LM Block Diffusion:
    concatenated `[x_noisy, x_clean]` of length `2L` uses shared positions
    `[0, 1, ..., L-1, 0, 1, ..., L-1]` so token `j` in `x_clean` has the exact same
    rotary embedding as token `j` in `x_noisy`.
    """

    def __init__(self, dim: int, base: float = 1024.0) -> None:
        super().__init__()
        half_rot = dim // 4
        angular_freq = (1.0 / base) ** torch.linspace(0.0, 1.0, steps=half_rot, dtype=torch.float32)
        self.register_buffer(
            "angular_freq",
            torch.cat([angular_freq, angular_freq.new_zeros(half_rot)]),
            persistent=False,
        )

    def forward(self, x_bthd: Tensor, positions: Tensor | None = None) -> Tensor:
        seq_len = x_bthd.size(1)
        if positions is None:
            pos = torch.arange(seq_len, dtype=torch.float32, device=x_bthd.device)
            theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        else:
            pos = positions.to(dtype=torch.float32, device=x_bthd.device)
            if pos.ndim == 1:
                theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
            elif pos.ndim == 2:
                theta = (pos[:, :, None] * self.angular_freq[None, None, :])[:, :, None, :]
            else:
                raise ValueError(f"Expected 1D or 2D positions, got shape {tuple(pos.shape)}")

        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_bthd.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), dim=-1).type_as(x_bthd)


class SinusoidalTimeEmbed(nn.Module):
    """Optional per-token continuous-time conditioning MLP (zero cross-token mixing)."""

    def __init__(self, dim: int, freq_dim: int = 128) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.fc1 = CastLinear(freq_dim, dim, bias=True)
        self.fc2 = CastLinear(dim, dim, bias=True)
        half = freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t_bt: Tensor) -> Tensor:
        args = t_bt.to(dtype=torch.float32)[..., None] * self.freqs
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.fc2(F.silu(self.fc1(emb)))


class DiffusionAttention(nn.Module):
    """Multi-head self-attention with QK-Norm, half-truncated RoPE, and optional value embeds."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        has_ve: bool = False,
        attn_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hdim = num_heads * head_dim
        self.attn_scale = attn_scale if attn_scale is not None else (0.12 if head_dim == 128 else head_dim**-0.5)

        self.qkv = CastLinear(dim, 3 * self.hdim, bias=False)
        self.proj = CastLinear(self.hdim, dim, bias=False)
        self.rotary = Rotary(head_dim)
        self.has_ve = has_ve
        if has_ve:
            self.ve_lamb = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        x: Tensor,
        positions: Tensor | None = None,
        attn_mask: Tensor | None = None,
        flex_block_mask: Any = None,
        ve: Tensor | None = None,
    ) -> Tensor:
        bsz, seq_len, _ = x.shape
        q, k, v = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim).unbind(dim=2)

        if self.has_ve and ve is not None:
            lam = self.ve_lamb.type_as(v)
            v = (1.0 - lam) * v + lam * ve.view(bsz, seq_len, self.num_heads, self.head_dim).type_as(v)

        q = F.rms_norm(q, (q.size(-1),))
        k = F.rms_norm(k, (k.size(-1),))
        q = self.rotary(q, positions=positions)
        k = self.rotary(k, positions=positions)

        y = run_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
            flex_block_mask=flex_block_mask,
            scale=self.attn_scale,
        ).transpose(1, 2)
        y = y.contiguous().view(bsz, seq_len, self.hdim)
        return self.proj(y)


class ReLUSquaredMLP(nn.Module):
    """Feed-forward block with ReLU^2 activation and zero-initialized output projection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        hdim = 4 * dim
        self.fc = CastLinear(dim, hdim, bias=False)
        self.proj = CastLinear(hdim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.fc(x).relu().square())


class DiffusionBlock(nn.Module):
    """Pre-RMSNorm Transformer block for bidirectional or block-diffusion attention."""

    def __init__(self, config: DiffusionConfig, has_ve: bool = False) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.model_dim)
        self.attn = DiffusionAttention(
            dim=config.model_dim,
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            has_ve=has_ve,
            attn_scale=config.attn_scale,
        )
        self.norm2 = RMSNorm(config.model_dim)
        self.mlp = ReLUSquaredMLP(config.model_dim)

    def forward(
        self,
        x: Tensor,
        positions: Tensor | None = None,
        attn_mask: Tensor | None = None,
        flex_block_mask: Any = None,
        ve: Tensor | None = None,
    ) -> Tensor:
        x = x + self.attn(
            self.norm1(x),
            positions=positions,
            attn_mask=attn_mask,
            flex_block_mask=flex_block_mask,
            ve=ve,
        )
        x = x + self.mlp(self.norm2(x))
        return x


def _softcap_weighted_ce(
    logits: Tensor,
    targets: Tensor,
    inv_t: Tensor,
    cap: float,
    real_vocab_size: int,
    total_tokens: float,
) -> Tensor:
    logits_real = logits[:, :real_vocab_size].float()
    if cap > 0:
        logits_real = cap * logits_real * (logits_real.square() + cap * cap).rsqrt()
    ce = F.cross_entropy(logits_real, targets, reduction="none")
    return (ce * inv_t).sum() / total_tokens


_COMPILED_SOFTCAP_CE = None


def _get_softcap_ce(device: torch.device):
    global _COMPILED_SOFTCAP_CE
    if device.type != "cuda":
        return _softcap_weighted_ce
    if _COMPILED_SOFTCAP_CE is None:
        _COMPILED_SOFTCAP_CE = torch.compile(_softcap_weighted_ce, dynamic=True)
    return _COMPILED_SOFTCAP_CE


class DiffusionGPT(nn.Module):
    """Modernized modded-nanogpt backbone for MDLM (Tracks 2 & 3) and Block Diffusion (Track 1)."""

    def __init__(self, config: DiffusionConfig | None = None) -> None:
        super().__init__()
        self.config = config or DiffusionConfig()
        c = self.config

        self.embed = nn.Embedding(c.vocab_size, c.model_dim)
        self.norm_in = RMSNorm(c.model_dim)

        # Shared value embeddings on the first k and last k layers (symmetric like modded-nanogpt).
        self.num_ve = min(3, c.num_layers // 2) if (c.use_value_embeds and c.num_layers >= 2) else 0
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(c.vocab_size, c.model_dim) for _ in range(self.num_ve)]
        )
        self._layer_ve_idx: list[int | None] = []
        for i in range(c.num_layers):
            if i < self.num_ve:
                self._layer_ve_idx.append(i)
            elif i >= c.num_layers - self.num_ve:
                self._layer_ve_idx.append(c.num_layers - 1 - i)
            else:
                self._layer_ve_idx.append(None)

        self.blocks = nn.ModuleList(
            [DiffusionBlock(c, has_ve=(self._layer_ve_idx[i] is not None)) for i in range(c.num_layers)]
        )

        # Symmetric U-Net skip connections: encoder layer i -> decoder layer (num_layers - 1 - i).
        self.num_unet_skips = (c.num_layers // 2) if (c.use_unet_skips and c.num_layers >= 2) else 0
        if self.num_unet_skips > 0:
            self.skip_weights = nn.Parameter(torch.ones(self.num_unet_skips))
        else:
            self.register_parameter("skip_weights", None)

        self.time_embed = SinusoidalTimeEmbed(c.model_dim) if c.use_time_cond else None
        self.norm_out = RMSNorm(c.model_dim)
        self.lm_head = CastLinear(c.model_dim, c.vocab_size, bias=False)
        self._compiled_backbone: Any = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights with zero-init residual/output projections (modded-nanogpt style)."""
        hidden_std = (0.33 / self.config.model_dim) ** 0.5
        for name, p in self.named_parameters():
            with torch.no_grad():
                if name == "lm_head.weight" or name.endswith("proj.weight"):
                    p.zero_()
                elif name == "embed.weight":
                    p.normal_(mean=0.0, std=1.0)
                elif name.startswith("value_embeds."):
                    p.normal_(mean=0.0, std=0.5)
                elif name == "time_embed.fc2.weight" or name.endswith(".bias"):
                    p.zero_()
                elif name.endswith(".gains") or name == "skip_weights":
                    p.fill_(1.0)
                elif name.endswith(".ve_lamb"):
                    p.fill_(0.5)
                elif name.endswith(".weight"):
                    p.normal_(mean=0.0, std=hidden_std)
                else:
                    raise RuntimeError(f"Unhandled parameter in reset_parameters: {name}")

    def _softcap_logits(self, logits: Tensor) -> Tensor:
        logits_fp32 = logits.float()
        cap = self.config.logit_softcap
        if cap > 0:
            return cap * logits_fp32 * (logits_fp32.square() + cap * cap).rsqrt()
        return logits_fp32

    def _project_logits(self, hidden: Tensor) -> Tensor:
        return self._softcap_logits(self.lm_head(hidden))

    def _forward_backbone(
        self,
        input_ids: Tensor,
        positions: Tensor | None = None,
        attn_mask: Tensor | None = None,
        flex_block_mask: Any = None,
        t_per_token: Tensor | None = None,
    ) -> Tensor:
        x = self.embed(input_ids)
        if (x.is_cuda and torch.cuda.is_bf16_supported()) or x.device.type == "tpu":
            x = x.bfloat16()
        x = self.norm_in(x)

        if self.time_embed is not None and t_per_token is not None:
            x = x + self.time_embed(t_per_token).type_as(x)

        ve_tensors = [ve(input_ids) for ve in self.value_embeds]

        skips: list[Tensor] = []
        n_layers = len(self.blocks)
        n_skips = self.num_unet_skips
        decoder_start = n_layers - n_skips

        for i, block in enumerate(self.blocks):
            if n_skips > 0 and i >= decoder_start:
                skip = skips.pop()
                skip_w = self.skip_weights[i - decoder_start].type_as(x)
                x = x + skip_w * skip

            ve_idx = self._layer_ve_idx[i]
            ve = ve_tensors[ve_idx] if ve_idx is not None else None
            x = block(
                x,
                positions=positions,
                attn_mask=attn_mask,
                flex_block_mask=flex_block_mask,
                ve=ve,
            )

            if n_skips > 0 and i < n_skips:
                skips.append(x)

        return self.norm_out(x)

    def _use_compiled_backbone(self, seq_len: int, device: torch.device) -> bool:
        return (
            self._compiled_backbone is not None
            and device.type in ("cuda", "tpu")
            and seq_len >= 256
        )

    def _run_backbone(
        self,
        input_ids: Tensor,
        positions: Tensor | None = None,
        attn_mask: Tensor | None = None,
        flex_block_mask: Any = None,
        t_per_token: Tensor | None = None,
    ) -> Tensor:
        if self._use_compiled_backbone(input_ids.size(1), input_ids.device):
            return self._compiled_backbone(
                input_ids,
                positions=positions,
                attn_mask=attn_mask,
                flex_block_mask=flex_block_mask,
                t_per_token=t_per_token,
            )
        return self._forward_backbone(
            input_ids,
            positions=positions,
            attn_mask=attn_mask,
            flex_block_mask=flex_block_mask,
            t_per_token=t_per_token,
        )

    def _masked_nelbo_loss(
        self,
        hidden: Tensor,
        x_0: Tensor,
        mask: Tensor,
        t_per_token: Tensor,
    ) -> Tensor:
        """Gather masked hidden states BEFORE `lm_head` and compute exact 1/t NELBO."""
        flat_mask = mask.reshape(-1)
        flat_hidden = hidden.reshape(-1, hidden.size(-1))

        masked_h = flat_hidden[flat_mask]
        masked_targets = x_0.reshape(-1)[flat_mask].long()
        inv_t = (1.0 / t_per_token.reshape(-1)[flat_mask]).float()

        logits = self.lm_head(masked_h)
        loss_fn = _get_softcap_ce(masked_h.device)
        return loss_fn(
            logits,
            masked_targets,
            inv_t,
            self.config.logit_softcap,
            self.config.real_vocab_size,
            float(x_0.numel()),
        )

    def forward_mdlm_train(
        self,
        x_0: Tensor,
        doc_ids: Tensor | None = None,
        eps: float = EVAL_EPS,
    ) -> Tensor:
        """Training forward pass for Full Bidirectional MDLM (Tracks 2 & 3).

        Uses batch-stratified `t ~ Uniform(eps, 1)`, masks tokens with `MASK_ID`,
        gathers hidden states strictly at masked positions before `lm_head`, and
        returns the exact `1/t`-weighted masked cross-entropy normalized by `x_0.numel()`.
        """
        bsz, seq_len = x_0.shape
        device = x_0.device

        # Stratified continuous t across the batch to reduce gradient variance.
        perm = torch.randperm(bsz, device=device)
        u = (perm.to(dtype=torch.float32) + torch.rand(bsz, device=device)) / float(bsz)
        t = eps + (1.0 - eps) * u  # (B,)
        t_per_token = t[:, None].expand(bsz, seq_len)

        mask = torch.rand((bsz, seq_len), device=device) < t_per_token
        x_noisy = torch.where(mask, self.config.mask_id, x_0)

        flex_mask = None
        attn_mask = None
        if doc_ids is not None:
            use_flex = (
                self.config.use_flex_attention
                and device.type == "cuda"
                and (self._compiled_backbone is None or self._use_compiled_backbone(seq_len, device))
            )
            if use_flex:
                flex_mask = build_mdlm_flex_block_mask(doc_ids, seq_len, device)
            if flex_mask is None:
                attn_mask = build_mdlm_attn_mask(doc_ids, seq_len, device)

        hidden = self._run_backbone(
            x_noisy,
            positions=None,
            attn_mask=attn_mask,
            flex_block_mask=flex_mask,
            t_per_token=t_per_token,
        )
        return self._masked_nelbo_loss(hidden, x_0, mask, t_per_token)

    def forward_block_train(
        self,
        x_0: Tensor,
        block_size: int = 16,
        eps: float = EVAL_EPS,
    ) -> Tensor:
        """Training forward pass for vectorized BD3-LM Block Diffusion (Track 1).

        Concatenates `[x_noisy, x_clean]` with shared RoPE positions `0..L-1` and the
        exact BD3-LM mask, slices noisy hidden states `h[:, :L]`, gathers masked
        positions before `lm_head`, and returns exact `1/t_b`-weighted NELBO.
        """
        bsz, seq_len = x_0.shape
        if seq_len % block_size != 0:
            raise ValueError(f"seq_len ({seq_len}) must be divisible by block_size ({block_size})")
        device = x_0.device
        num_blocks = seq_len // block_size
        total_blocks = bsz * num_blocks

        # Stratified continuous t_b across all (B, num_blocks), randomly permuted across positions.
        perm = torch.randperm(total_blocks, device=device)
        u = (perm.to(dtype=torch.float32) + torch.rand(total_blocks, device=device)) / float(total_blocks)
        t_blocks = (eps + (1.0 - eps) * u).view(bsz, num_blocks)
        t_per_token = t_blocks.repeat_interleave(block_size, dim=1)  # (B, L)

        mask = torch.rand((bsz, seq_len), device=device) < t_per_token
        x_noisy = torch.where(mask, self.config.mask_id, x_0)
        x_both = torch.cat([x_noisy, x_0], dim=1)  # (B, 2L)

        pos = torch.arange(seq_len, device=device)
        positions = torch.cat([pos, pos], dim=0)  # [0..L-1, 0..L-1]

        t_both = (
            torch.cat([t_per_token, torch.zeros_like(t_per_token)], dim=1)
            if self.time_embed is not None
            else None
        )

        flex_mask = None
        attn_mask = None
        use_flex = (
            self.config.use_flex_attention
            and device.type == "cuda"
            and (self._compiled_backbone is None or self._use_compiled_backbone(2 * seq_len, device))
        )
        if use_flex:
            flex_mask = get_block_diffusion_flex_block_mask(seq_len, block_size, device)
        if flex_mask is None:
            attn_mask = get_block_diffusion_mask(seq_len, block_size, device)

        hidden_both = self._run_backbone(
            x_both,
            positions=positions,
            attn_mask=attn_mask,
            flex_block_mask=flex_mask,
            t_per_token=t_both,
        )
        hidden_noisy = hidden_both[:, :seq_len, :]
        return self._masked_nelbo_loss(hidden_noisy, x_0, mask, t_per_token)

    def forward_eval_mdlm(
        self,
        x_noisy: Tensor,
        t: Tensor | None = None,
    ) -> Tensor:
        """Evaluation forward pass for Tracks 2 & 3 (`eval/harness.py` contract).

        Receives ONLY `x_noisy` (and `t`); zero access to ground-truth `x_0`.
        Returns full FP32 softcapped logits of shape `(B, L, PADDED_VOCAB_SIZE)`.
        """
        bsz, seq_len = x_noisy.shape
        t_per_token = None
        if self.time_embed is not None and t is not None:
            t_tensor = t.to(device=x_noisy.device, dtype=torch.float32)
            if t_tensor.ndim == 0:
                t_per_token = t_tensor.expand(bsz, seq_len)
            elif t_tensor.ndim == 1:
                t_per_token = t_tensor[:, None].expand(bsz, seq_len)
            else:
                t_per_token = t_tensor

        hidden = self._run_backbone(
            x_noisy,
            positions=None,
            attn_mask=None,
            flex_block_mask=None,
            t_per_token=t_per_token,
        )
        return self._project_logits(hidden)

    def forward_eval_block(
        self,
        x_noisy: Tensor,
        x_clean: Tensor,
        t_blocks: Tensor | None,
        block_size: int,
    ) -> Tensor:
        """Evaluation forward pass for Track 1 Block Diffusion (`eval/harness.py` contract).

        Runs vectorized `[x_noisy, x_clean]` under the exact BD3-LM mask with shared
        RoPE positions `0..L-1` and returns noisy-stream logits `(B, L, PADDED_VOCAB_SIZE)`.
        Mathematically guaranteed 0.0 leakage from `x_clean[blocks >= b]` and `x_noisy[blocks != b]`.
        """
        if x_noisy.shape != x_clean.shape:
            raise ValueError(
                f"x_noisy shape {tuple(x_noisy.shape)} must match x_clean shape {tuple(x_clean.shape)}"
            )
        bsz, seq_len = x_noisy.shape
        if seq_len % block_size != 0:
            raise ValueError(f"seq_len ({seq_len}) must be divisible by block_size ({block_size})")
        device = x_noisy.device

        x_both = torch.cat([x_noisy, x_clean], dim=1)
        pos = torch.arange(seq_len, device=device)
        positions = torch.cat([pos, pos], dim=0)

        t_both = None
        if self.time_embed is not None and t_blocks is not None:
            t_tok = t_blocks.to(device=device, dtype=torch.float32).repeat_interleave(block_size, dim=1)
            t_both = torch.cat([t_tok, torch.zeros_like(t_tok)], dim=1)

        flex_mask = None
        attn_mask = None
        use_flex = (
            self.config.use_flex_attention
            and device.type == "cuda"
            and (self._compiled_backbone is None or self._use_compiled_backbone(2 * seq_len, device))
        )
        if use_flex:
            flex_mask = get_block_diffusion_flex_block_mask(seq_len, block_size, device)
        if flex_mask is None:
            attn_mask = get_block_diffusion_mask(seq_len, block_size, device)

        hidden_both = self._run_backbone(
            x_both,
            positions=positions,
            attn_mask=attn_mask,
            flex_block_mask=flex_mask,
            t_per_token=t_both,
        )
        hidden_noisy = hidden_both[:, :seq_len, :]
        return self._project_logits(hidden_noisy)
