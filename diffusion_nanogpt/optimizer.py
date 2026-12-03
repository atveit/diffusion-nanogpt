"""Muon (orthogonalized momentum) and AdamW optimizer setup for Diffusion-NanoGPT."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer

# Standard 5-step quintic Newton-Schulz coefficients (modded-nanogpt).
_NS5_COEFFS = ((3.4445, -4.7750, 2.0315),) * 5

# Polar Express 5-step optimal polynomial schedule (faster spectral convergence).
_POLAR_EXPRESS_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def zeropower_via_newtonschulz5(
    G: Tensor,
    steps: int = 5,
    polar_express: bool = False,
) -> Tensor:
    """Compute approximate orthogonal polar factor of 2D+ tensor `G` via Newton-Schulz."""
    if G.ndim < 2:
        raise ValueError(f"Expected tensor with ndim >= 2, got shape {tuple(G.shape)}")

    compute_dtype = (
        torch.bfloat16
        if (G.is_cuda and torch.cuda.is_bf16_supported()) or G.device.type == "tpu"
        else torch.float32
    )
    X = G.to(dtype=compute_dtype)
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT

    # Normalize spectral norm to <= 1.
    norm = X.norm(dim=(-2, -1), keepdim=True)
    if polar_express:
        X = X / (norm * 1.02 + 1e-6)
        coeffs = _POLAR_EXPRESS_COEFFS[:steps]
    else:
        X = X / (norm + 1e-7)
        coeffs = _NS5_COEFFS[:steps]

    for a, b, c in coeffs:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT
    return X.to(dtype=G.dtype)


def _muon_compute_update(
    grad: Tensor,
    momentum_buf: Tensor,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    polar_express: bool = False,
) -> Tensor:
    momentum_buf.lerp_(grad, 1.0 - momentum)
    update = grad.lerp(momentum_buf, momentum) if nesterov else momentum_buf
    update = zeropower_via_newtonschulz5(update, steps=ns_steps, polar_express=polar_express)
    aspect_scale = max(1.0, grad.size(-2) / float(grad.size(-1))) ** 0.5
    return update * aspect_scale


_COMPILED_MUON_COMPUTE_UPDATE = None


def _get_muon_compute_update(device: torch.device):
    """Return a compiled `_muon_compute_update` on CUDA (lazily initialized) or eager on CPU."""
    global _COMPILED_MUON_COMPUTE_UPDATE
    if device.type != "cuda":
        return _muon_compute_update
    if _COMPILED_MUON_COMPUTE_UPDATE is None:
        _COMPILED_MUON_COMPUTE_UPDATE = torch.compile(_muon_compute_update, dynamic=False)
    return _COMPILED_MUON_COMPUTE_UPDATE


class Muon(Optimizer):
    """Momentum Orthogonalized by Newton-Schulz (Muon) optimizer.

    Supports both distributed DDP parameter sharding (grouping by `(shape, dtype)`
    for safe `dist.all_gather`) and single-GPU / CPU execution seamlessly.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 0.025,
        weight_decay: float = 0.05,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        polar_express: bool = False,
        cautious_wd: bool = True,
    ) -> None:
        param_list = list(params)
        if not param_list:
            raise ValueError("Muon received an empty parameter list")
        for p in param_list:
            if p.ndim < 2:
                raise ValueError(f"Muon only supports >=2D parameters, got shape {tuple(p.shape)}")
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            polar_express=polar_express,
            cautious_wd=cautious_wd,
        )
        super().__init__(param_list, defaults)

    def _apply_update(self, p: nn.Parameter, group: dict) -> None:
        if p.grad is None:
            return
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(p)
        compute_fn = _get_muon_compute_update(p.device)
        update = compute_fn(
            p.grad,
            state["momentum_buffer"],
            momentum=group["momentum"],
            nesterov=group["nesterov"],
            ns_steps=group["ns_steps"],
            polar_express=group["polar_express"],
        )
        lr = group["lr"]
        wd = group["weight_decay"]
        if wd > 0.0:
            if group["cautious_wd"]:
                mask = (update * p >= 0).to(dtype=p.dtype)
                p.add_(p * mask, alpha=-lr * wd)
            else:
                p.mul_(1.0 - lr * wd)
        p.add_(update, alpha=-lr)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if not use_dist:
            for group in self.param_groups:
                for p in group["params"]:
                    self._apply_update(p, group)
            return loss

        world_size = dist.get_world_size()
        rank = dist.get_rank()

        for group in self.param_groups:
            # Group by (shape, dtype, device) so every `all_gather` bucket has identical tensor geometry.
            buckets: dict[tuple[torch.Size, torch.dtype, torch.device], list[nn.Parameter]] = defaultdict(list)
            for p in group["params"]:
                buckets[(p.shape, p.dtype, p.device)].append(p)

            for bucket_params in buckets.values():
                rem = len(bucket_params) % world_size
                pad_count = (world_size - rem) % world_size
                padded: list[Tensor] = list(bucket_params) + [
                    torch.empty_like(bucket_params[0]) for _ in range(pad_count)
                ]
                for base_i in range(0, len(padded), world_size):
                    owner_idx = base_i + rank
                    if owner_idx < len(bucket_params):
                        self._apply_update(bucket_params[owner_idx], group)
                    dist.all_gather(padded[base_i : base_i + world_size], padded[owner_idx])

        return loss


def build_optimizers(
    model: nn.Module,
    lr_embed: float = 0.6,
    lr_head: float = 0.004,
    lr_scalar: float = 0.015,
    lr_muon: float = 0.025,
    weight_decay_adamw: float = 0.001,
    weight_decay_muon: float = 0.05,
    momentum: float = 0.95,
    polar_express: bool = False,
    cautious_wd: bool = True,
    betas: tuple[float, float] = (0.8, 0.95),
    eps: float = 1e-10,
) -> list[Optimizer]:
    """Partition all parameters of `DiffusionGPT` into `[AdamW, Muon]`."""
    embed_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    scalar_params: list[nn.Parameter] = []
    muon_params: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "embed.weight" or name.startswith("value_embeds."):
            embed_params.append(p)
        elif name == "lm_head.weight":
            head_params.append(p)
        elif name.startswith("blocks.") and p.ndim >= 2:
            muon_params.append(p)
        else:
            scalar_params.append(p)

    adamw_groups: list[dict] = []
    if embed_params:
        adamw_groups.append({"params": embed_params, "lr": lr_embed})
    if head_params:
        adamw_groups.append({"params": head_params, "lr": lr_head})
    if scalar_params:
        adamw_groups.append({"params": scalar_params, "lr": lr_scalar})

    all_cuda = all(p.is_cuda for p in model.parameters() if p.requires_grad)
    adamw_opt = AdamW(
        adamw_groups,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay_adamw,
        fused=all_cuda,
    )

    optimizers: list[Optimizer] = [adamw_opt]
    if muon_params:
        muon_opt = Muon(
            muon_params,
            lr=lr_muon,
            weight_decay=weight_decay_muon,
            momentum=momentum,
            polar_express=polar_express,
            cautious_wd=cautious_wd,
        )
        optimizers.append(muon_opt)

    # Verify exact partition of trainable parameters.
    assigned = [p for opt in optimizers for g in opt.param_groups for p in g["params"]]
    trainable = [p for p in model.parameters() if p.requires_grad]
    if len(assigned) != len(trainable) or set(assigned) != set(trainable):
        raise RuntimeError("Optimizer parameter partition does not match model parameters")

    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    return optimizers
