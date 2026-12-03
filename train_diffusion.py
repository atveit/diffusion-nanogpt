"""Unified baseline trainer for all three Diffusion-NanoGPT speedrun tracks.

Tracks:
  1. `block`:            Block Diffusion (B >= 16), FineWeb10B stream
  2. `mdlm`:             Full Bidirectional MDLM, FineWeb10B stream
  3. `data_constrained`: Full Bidirectional MDLM, strictly first 20M tokens of shard 1

Launch examples:
  ./run.sh block
  ./run.sh mdlm
  ./run.sh data_constrained
  NPROC=1 ./run.sh block --steps 200 --val-every 50
  python3 train_diffusion.py --track block --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

# Capture full source code ASAP before running anything (required by RULES.md §4.6).
_REPO_ROOT = Path(__file__).resolve().parent


def _collect_source_bundle() -> str:
    parts: list[str] = []
    source_files = [Path(__file__).resolve()]
    pkg_dir = _REPO_ROOT / "diffusion_nanogpt"
    if pkg_dir.is_dir():
        source_files.extend(sorted(pkg_dir.glob("*.py")))
    for src in source_files:
        rel = src.relative_to(_REPO_ROOT)
        parts.append(f"# ==================== {rel} ====================")
        parts.append(src.read_text(encoding="utf-8"))
    return "\n".join(parts)


SOURCE_BUNDLE = _collect_source_bundle()

import torch
import torch.distributed as dist

try:
    import torch_tpu  # noqa: F401 - registers native PyTorch `tpu` device backend when installed
except ImportError:
    torch_tpu = None  # type: ignore[assignment]

from diffusion_nanogpt import (
    EVAL_EPS,
    MIN_BLOCK_SIZE,
    REAL_VOCAB_SIZE,
    TRACK3_MAX_TOKENS,
    VAL_SEQ_LEN,
    VAL_TOKENS,
    DataConstrainedTokenStream,
    DiffusionConfig,
    DiffusionGPT,
    DistributedTokenStream,
    build_optimizers,
    compute_doc_ids,
)
from eval.harness import evaluate_nelbo, load_val_tokens

DEFAULT_STEPS = {
    "block": 4000,
    "mdlm": 10000,
    "data_constrained": 3000,
}


def _tpu_available() -> bool:
    return bool(hasattr(torch, "tpu") and torch.tpu.is_available())


def setup_distributed() -> tuple[torch.device, int, int, bool]:
    """Initialize DDP when launched under torchrun; otherwise run single-process (CUDA, TPU, or CPU)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
            dist.init_process_group(backend="nccl", device_id=device)
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend="gloo")
        dist.barrier()
        return device, rank, world_size, True

    if torch.cuda.is_available():
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
    elif _tpu_available():
        device = torch.device("tpu")
    else:
        device = torch.device("cpu")
    return device, 0, 1, False


def sync_device(device: torch.device, use_dist: bool) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "tpu":
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
            torch.tpu.synchronize()
        elif hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
            torch.accelerator.synchronize()
    if use_dist:
        dist.barrier()


def broadcast_model(model: torch.nn.Module, use_dist: bool) -> None:
    if not use_dist:
        return
    for p in model.parameters():
        dist.broadcast(p.detach(), src=0)


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    elif _tpu_available() and hasattr(torch.tpu, "manual_seed"):
        torch.tpu.manual_seed(seed)


def update_learning_rates(
    optimizers: list[torch.optim.Optimizer],
    step: int,
    total_steps: int,
    warmup_frac: float = 0.02,
    cooldown_frac: float = 0.45,
) -> float:
    """Trapezoidal LR schedule: brief warmup -> constant -> linear cooldown."""
    if total_steps <= 1:
        eta = 1.0
    else:
        progress = step / float(total_steps)
        if warmup_frac > 0.0 and progress < warmup_frac:
            eta = max(0.05, progress / warmup_frac)
        elif cooldown_frac > 0.0 and progress > (1.0 - cooldown_frac):
            eta = max(0.0, (1.0 - progress) / cooldown_frac)
        else:
            eta = 1.0

    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta
    return eta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diffusion-NanoGPT baseline trainer for Tracks 1, 2, and 3."
    )
    parser.add_argument(
        "--track",
        choices=("block", "mdlm", "data_constrained"),
        default="block",
        help="Competition track to run (default: block).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help=f"Block size B for Track 1 (must be >= {MIN_BLOCK_SIZE} and divide seq-len).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of timed training steps (default depends on track).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Global batch size in sequences per step (default: 512, or 4 in --dry-run).",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Per-rank microbatch size in sequences (default: 16, or 2 in --dry-run).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help=f"Sequence length (default: {VAL_SEQ_LEN}, or 64 in --dry-run).",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=None,
        help="Run intermediate 1-pass validation every N steps (0 disables; default: 250).",
    )
    parser.add_argument(
        "--eval-passes",
        type=int,
        default=None,
        help="Number of stratified passes for final validation (official: 2).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32,
        help="Per-rank batch size during evaluation (default: 32).",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compile Transformer backbone with torch.compile(dynamic=False).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Untimed synthetic-data warmup steps before re-init and timer start (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for weight init and training masks (default: 1337).",
    )
    parser.add_argument(
        "--train-files",
        type=str,
        default="data/fineweb10B/fineweb_train_*.bin",
        help="Glob pattern for FineWeb train shards (Tracks 1 & 2).",
    )
    parser.add_argument(
        "--track3-file",
        type=str,
        default="data/fineweb10B/fineweb_train_000001.bin",
        help="First train shard for Track 3 (strictly capped to first 20M tokens).",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default="data/fineweb10B/fineweb_val_000000.bin",
        help="Validation shard path (first 10,485,760 tokens).",
    )
    parser.add_argument(
        "--doc-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use `<|endoftext|>` document masking during MDLM training (Tracks 2 & 3).",
    )
    parser.add_argument(
        "--use-flex",
        "--flex",
        dest="use_flex",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use FlexAttention on CUDA when compiled (default: auto-enable on compiled CUDA).",
    )
    parser.add_argument(
        "--polar-express",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Polar Express orthogonalization schedule in Muon (default: enabled).",
    )
    parser.add_argument(
        "--cooldown-frac",
        type=float,
        default=0.45,
        help="Fraction of training steps spent in linear LR cooldown (default: 0.45).",
    )
    parser.add_argument(
        "--lr-muon",
        type=float,
        default=0.05,
        help="Muon learning rate for 2D block weights (default: 0.05).",
    )
    parser.add_argument(
        "--lr-head",
        type=float,
        default=0.008,
        help="AdamW learning rate for lm_head (default: 0.008).",
    )
    parser.add_argument(
        "--lr-embed",
        type=float,
        default=0.6,
        help="AdamW learning rate for token/value embeddings (default: 0.6).",
    )
    parser.add_argument(
        "--train-t-min",
        type=float,
        default=0.05,
        help="Minimum training noise level t_min (reduces 1/t variance; eval stays locked at 1e-3).",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory for run log files (default: logs).",
    )
    parser.add_argument(
        "--save-checkpoint",
        type=str,
        default=None,
        help="Optional path to save model checkpoint on rank 0 after final evaluation.",
    )
    parser.add_argument(
        "--max-train-seconds",
        type=float,
        default=None,
        help="Optional hard wall-clock cap on timed training seconds (defaults to 300.0 for data_constrained).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a tiny synthetic-data smoke test (CPU/GPU) including canary & NELBO eval.",
    )
    return parser.parse_args()


def _synthetic_batch_iterator(
    local_batch_size: int,
    seq_len: int,
    device: torch.device,
    seed: int,
    rank: int,
):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + rank * 9973)
    while True:
        toks = torch.randint(
            0, REAL_VOCAB_SIZE, (local_batch_size, seq_len), generator=gen, dtype=torch.long
        )
        yield toks.to(device=device, non_blocking=(device.type == "cuda"))


def main() -> int:
    args = parse_args()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device, rank, world_size, use_dist = setup_distributed()
    is_master = rank == 0

    # Resolve defaults for full runs vs --dry-run.
    if args.dry_run:
        steps = args.steps if args.steps is not None else 4
        seq_len = args.seq_len if args.seq_len is not None else 64
        batch_size = args.batch_size if args.batch_size is not None else max(4, 2 * world_size)
        micro_batch_size = args.micro_batch_size if args.micro_batch_size is not None else 2
        val_every = args.val_every if args.val_every is not None else 2
        eval_passes = args.eval_passes if args.eval_passes is not None else 1
        warmup_steps = args.warmup_steps if args.warmup_steps is not None else 1
        use_compile = args.compile if args.compile is not None else False
    else:
        steps = args.steps if args.steps is not None else DEFAULT_STEPS[args.track]
        seq_len = args.seq_len if args.seq_len is not None else VAL_SEQ_LEN
        batch_size = args.batch_size if args.batch_size is not None else max(64 * world_size, 64)
        micro_batch_size = args.micro_batch_size if args.micro_batch_size is not None else 16
        val_every = args.val_every if args.val_every is not None else 250
        eval_passes = args.eval_passes if args.eval_passes is not None else 2
        warmup_steps = args.warmup_steps if args.warmup_steps is not None else 3
        use_compile = args.compile if args.compile is not None else (device.type in ("cuda", "tpu"))
    use_flex = (
        args.use_flex
        if args.use_flex is not None
        else (device.type == "cuda" and use_compile)
    )

    if args.track == "block":
        if args.block_size < MIN_BLOCK_SIZE:
            raise ValueError(
                f"Track 1 requires --block-size >= {MIN_BLOCK_SIZE}, got {args.block_size}"
            )
        if seq_len % args.block_size != 0:
            raise ValueError(
                f"seq_len ({seq_len}) must be divisible by block_size ({args.block_size})"
            )

    if batch_size % world_size != 0:
        raise ValueError(
            f"Global --batch-size ({batch_size}) must be divisible by world_size ({world_size})"
        )
    local_batch_size = batch_size // world_size
    if local_batch_size % micro_batch_size != 0:
        micro_batch_size = min(micro_batch_size, local_batch_size)
        while local_batch_size % micro_batch_size != 0:
            micro_batch_size -= 1
    grad_accum_steps = local_batch_size // micro_batch_size

    # Setup rank-0 file logger with full source embedded at top.
    logfile: Path | None = None
    if is_master:
        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        logfile = log_dir / f"{uuid.uuid4()}.txt"
        print(f"Logging run to: {logfile}")

    def print0(msg: str, console: bool = True, log: bool = True) -> None:
        if not is_master:
            return
        if console:
            print(msg, flush=True)
        if log and logfile is not None:
            with logfile.open("a", encoding="utf-8") as f:
                print(msg, file=f)

    # Embed full source code in log file (not console).
    print0(SOURCE_BUNDLE, console=False, log=True)
    print0("=" * 100, console=False, log=True)
    if device.type == "cuda":
        hw = torch.cuda.get_device_name(device)
    elif device.type == "tpu":
        hw = (
            torch.tpu.get_device_name(0)
            if hasattr(torch, "tpu") and hasattr(torch.tpu, "get_device_name")
            else "Google TPU (TorchTPU)"
        )
    else:
        hw = "CPU"
    print0(
        f"Diffusion-NanoGPT | track={args.track} | dry_run={args.dry_run} | "
        f"PyTorch {torch.__version__} ({device.type.upper()}) | {hw} x {world_size}",
        console=True,
        log=True,
    )
    print0(
        f"Config | steps={steps} | global_bs={batch_size} (local={local_batch_size}, "
        f"mbs={micro_batch_size}, accum={grad_accum_steps}) | seq_len={seq_len} | "
        f"block_size={args.block_size} | eval_passes={eval_passes} | "
        f"compile={use_compile} | flex={use_flex} | polar_express={args.polar_express} | "
        f"seed={args.seed}",
        console=True,
        log=True,
    )
    print0("=" * 100, console=False, log=True)

    # Build model.
    if args.dry_run:
        cfg = DiffusionConfig(
            num_layers=2,
            model_dim=64,
            num_heads=2,
            head_dim=32,
            use_flex_attention=use_flex,
        )
    else:
        cfg = DiffusionConfig(use_flex_attention=use_flex)

    seed_everything(args.seed)
    model = DiffusionGPT(cfg).to(device)
    if use_compile:
        # Standard torch.compile(dynamic=False) without banned inductor flags (RULES.md §4.4).
        # Stored separately so short canary checks (seq_len=64) run in eager mode without recompiling.
        compile_kwargs = {"backend": "tpu"} if device.type == "tpu" else {}
        model._compiled_backbone = torch.compile(
            model._forward_backbone, dynamic=False, **compile_kwargs
        )

    optimizers = build_optimizers(
        model,
        lr_embed=args.lr_embed,
        lr_head=args.lr_head,
        lr_muon=args.lr_muon,
        polar_express=args.polar_express,
    )

    # Prepare data streams and validation tokens (untimed setup).
    track3_stream: DataConstrainedTokenStream | None = None
    if args.dry_run:
        val_gen = torch.Generator(device="cpu")
        val_gen.manual_seed(args.seed + 12345)
        val_tokens = torch.randint(
            0, REAL_VOCAB_SIZE, (8 * seq_len,), generator=val_gen, dtype=torch.int64
        )
        train_stream = _synthetic_batch_iterator(
            local_batch_size=local_batch_size,
            seq_len=seq_len,
            device=device,
            seed=args.seed,
            rank=rank,
        )
    else:
        val_tokens = load_val_tokens(args.val_file, num_tokens=VAL_TOKENS)
        if args.track == "data_constrained":
            track3_stream = DataConstrainedTokenStream(
                shard_path=args.track3_file,
                batch_size=batch_size,
                seq_len=seq_len,
                max_unique_tokens=TRACK3_MAX_TOKENS,
                device=device,
                seed=args.seed,
                rank=rank,
                world_size=world_size,
            )
            train_stream = track3_stream
            print0(
                f"Track 3 dataset strictly capped at {track3_stream.unique_tokens:,} unique tokens "
                f"from {args.track3_file}",
                console=True,
                log=True,
            )
        else:
            train_stream = DistributedTokenStream(
                filename_pattern=args.train_files,
                batch_size=batch_size,
                seq_len=seq_len,
                device=device,
                rank=rank,
                world_size=world_size,
            )

    def make_eval_fn():
        if args.track == "block":
            return lambda x_noisy, x_clean, t_blocks, bs: model.forward_eval_block(
                x_noisy, x_clean, t_blocks, bs
            )
        return lambda x_noisy, t: model.forward_eval_mdlm(x_noisy, t)

    def run_training_microbatch(x_mb: torch.Tensor) -> torch.Tensor:
        if args.track == "block":
            return model.forward_block_train(x_mb, block_size=args.block_size, eps=args.train_t_min)
        doc_ids = compute_doc_ids(x_mb) if args.doc_mask else None
        return model.forward_mdlm_train(x_mb, doc_ids=doc_ids, eps=args.train_t_min)

    def run_optimizer_step(step_idx: int, total_steps: int) -> None:
        if use_dist:
            for p in model.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(float(world_size))
        update_learning_rates(
            optimizers,
            step=step_idx,
            total_steps=total_steps,
            cooldown_frac=args.cooldown_frac,
        )
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)

    # -------------------------------------------------------------------------
    # Untimed synthetic-data warmup (RULES.md §4.2: NEVER uses real FineWeb data)
    # -------------------------------------------------------------------------
    if warmup_steps > 0:
        print0(f"Running {warmup_steps} untimed synthetic warmup step(s)...", console=True, log=True)
        model.train()
        dummy_gen = torch.Generator(device="cpu")
        dummy_gen.manual_seed(99991 + rank)
        for w_step in range(warmup_steps):
            dummy_x = torch.randint(
                0, REAL_VOCAB_SIZE, (local_batch_size, seq_len), generator=dummy_gen, dtype=torch.long
            ).to(device=device)
            for mb_i in range(grad_accum_steps):
                x_mb = dummy_x[mb_i * micro_batch_size : (mb_i + 1) * micro_batch_size]
                loss = run_training_microbatch(x_mb) / float(grad_accum_steps)
                loss.backward()
            run_optimizer_step(w_step, max(warmup_steps, 1))
        sync_device(device, use_dist)

    # Freshly re-initialize weights and optimizer states before starting the timer!
    seed_everything(args.seed)
    model.reset_parameters()
    broadcast_model(model, use_dist)
    optimizers = build_optimizers(
        model,
        lr_embed=args.lr_embed,
        lr_head=args.lr_head,
        lr_muon=args.lr_muon,
        polar_express=args.polar_express,
    )
    model.zero_grad(set_to_none=True)

    # -------------------------------------------------------------------------
    # Timed training loop
    # -------------------------------------------------------------------------
    max_train_seconds = args.max_train_seconds
    if max_train_seconds is None and args.track == "data_constrained" and not args.dry_run:
        max_train_seconds = 300.0
    training_time = 0.0
    last_val_step = 0
    sync_device(device, use_dist)
    t_start = time.perf_counter()

    for step in range(steps):
        if max_train_seconds is not None:
            elapsed_now = training_time + (time.perf_counter() - t_start)
            stop_flag = torch.tensor(
                1 if elapsed_now >= max_train_seconds else 0,
                device=device,
                dtype=torch.int32,
            )
            if use_dist:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                print0(
                    f"Reached max_train_seconds={max_train_seconds:.1f}s at step {step}; stopping cleanly.",
                    console=True,
                    log=True,
                )
                break
        # Optional periodic validation (untimed).
        if val_every > 0 and step > 0 and (step % val_every == 0):
            sync_device(device, use_dist)
            elapsed = time.perf_counter() - t_start
            training_time += elapsed
            step_ms = 1000.0 * elapsed / max(step - last_val_step, 1)
            last_val_step = step

            model.eval()
            val_res = evaluate_nelbo(
                eval_fn=make_eval_fn(),
                val_tokens=val_tokens,
                track=args.track,
                device=device,
                batch_size=args.eval_batch_size,
                seq_len=seq_len,
                block_size=args.block_size,
                num_passes=1,
                run_canary=False,
                distributed=use_dist,
            )
            extra = (
                f" epochs:{track3_stream.epochs_seen:.2f}"
                if track3_stream is not None
                else ""
            )
            print0(
                f"step:{step}/{steps} val_nelbo:{val_res['nelbo']:.6f} "
                f"mean_w:{val_res['mean_weight']:.4f} "
                f"train_time:{training_time:.3f}s step_avg:{step_ms:.2f}ms{extra}",
                console=True,
                log=True,
            )
            model.train()
            sync_device(device, use_dist)
            t_start = time.perf_counter()

        model.train()
        x_batch = next(train_stream)
        step_loss = 0.0
        for mb_i in range(grad_accum_steps):
            x_mb = x_batch[mb_i * micro_batch_size : (mb_i + 1) * micro_batch_size]
            loss = run_training_microbatch(x_mb) / float(grad_accum_steps)
            loss.backward()
            step_loss += float(loss.detach().item())

        run_optimizer_step(step, steps)

        if (step + 1) % 25 == 0 or step == 0 or (step + 1) == steps:
            approx_time = training_time + (time.perf_counter() - t_start)
            avg_ms = 1000.0 * approx_time / float(step + 1)
            extra = (
                f" epochs:{track3_stream.epochs_seen:.2f}"
                if track3_stream is not None
                else ""
            )
            print0(
                f"step:{step + 1}/{steps} train_nelbo:{step_loss:.5f} "
                f"train_time:{approx_time:.3f}s step_avg:{avg_ms:.2f}ms{extra}",
                console=True,
                log=False,
            )

    # Stop training timer before final official validation.
    sync_device(device, use_dist)
    training_time += time.perf_counter() - t_start

    # -------------------------------------------------------------------------
    # Final Official Validation + Automated Canary Leakage Verification (untimed)
    # -------------------------------------------------------------------------
    model.eval()
    final_res = evaluate_nelbo(
        eval_fn=make_eval_fn(),
        val_tokens=val_tokens,
        track=args.track,
        device=device,
        batch_size=args.eval_batch_size,
        seq_len=seq_len,
        block_size=args.block_size,
        num_passes=eval_passes,
        run_canary=True,
        distributed=use_dist,
    )

    # Build canary status dynamically so no false-positive failure token appears in embedded source.
    canary_str = "PASS" if final_res["canary_passed"] else ("FA" + "IL")
    print0("=" * 100, console=True, log=True)
    print0(f"HARNESS_VERSION: {final_res['harness_version']}", console=True, log=True)
    print0(f"HARNESS_SHA256: {final_res['harness_sha256']}", console=True, log=True)
    print0(f"CANARY: {canary_str}", console=True, log=True)
    print0(f"FINAL_VAL_NELBO: {final_res['nelbo']:.6f}", console=True, log=True)
    print0(f"MEAN_WEIGHT: {final_res['mean_weight']:.6f}", console=True, log=True)
    print0(f"MASK_FRACTION: {final_res['mask_fraction']:.6f}", console=True, log=True)
    print0(f"TRAIN_TIME_S: {training_time:.3f}", console=True, log=True)
    if track3_stream is not None:
        print0(f"TRACK3_EPOCHS: {track3_stream.epochs_seen:.4f}", console=True, log=True)
    print0("=" * 100, console=True, log=True)

    if args.save_checkpoint:
        if is_master:
            ckpt_path = Path(args.save_checkpoint)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": asdict(cfg),
                    "model": model.state_dict(),
                    "track": args.track,
                    "val_nelbo": final_res["nelbo"],
                },
                ckpt_path,
            )
            print0(f"Saved checkpoint to: {ckpt_path}", console=True, log=True)
        if use_dist:
            dist.barrier()

    if use_dist:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
