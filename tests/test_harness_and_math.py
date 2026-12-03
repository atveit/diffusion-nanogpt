"""Comprehensive CPU-friendly unit and anti-gaming tests for Diffusion-NanoGPT."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion_nanogpt.attention import build_block_diffusion_mask, build_mdlm_attn_mask
from diffusion_nanogpt.data import DataConstrainedTokenStream, compute_doc_ids, load_data_shard
from diffusion_nanogpt.model import DiffusionConfig, DiffusionGPT
from diffusion_nanogpt.optimizer import build_optimizers
from diffusion_nanogpt.sampling import sample_block_diffusion, sample_mdlm_parallel
from eval.harness import (
    EOT_ID,
    EVAL_EPS,
    EVAL_SEED,
    EVAL_STRATA,
    MASK_ID,
    MIN_BLOCK_SIZE,
    PADDED_VOCAB_SIZE,
    REAL_VOCAB_SIZE,
    TRACK3_MAX_TOKENS,
    evaluate_nelbo,
    load_val_tokens,
    run_canary_checks,
    sample_eval_batch_masks,
)
from eval.verify_pvalue import parse_log_file


def _make_tiny_model(use_time_cond: bool = False) -> DiffusionGPT:
    cfg = DiffusionConfig(
        vocab_size=PADDED_VOCAB_SIZE,
        real_vocab_size=REAL_VOCAB_SIZE,
        mask_id=MASK_ID,
        num_layers=2,
        model_dim=64,
        num_heads=2,
        head_dim=32,
        use_unet_skips=True,
        use_value_embeds=True,
        use_time_cond=use_time_cond,
    )
    model = DiffusionGPT(cfg)
    # Give lm_head and residual projections non-zero weights so leakage checks are non-trivial.
    torch.manual_seed(42)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "weight" in name and p.ndim >= 2:
                p.normal_(0.0, 0.05)
    model.eval()
    return model


def _write_fake_shard(path: Path, tokens: np.ndarray) -> None:
    header = np.zeros(256, dtype=np.int32)
    header[0] = 20240520
    header[1] = 1
    header[2] = len(tokens)
    with path.open("wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())


class TestEvalHarnessAndMath(unittest.TestCase):
    def test_mask_sampling_batch_and_shard_invariance(self) -> None:
        """Per-sequence SplitMix64 seeding must be bit-identical across batchings."""
        for track in ("mdlm", "block"):
            seq_all = torch.arange(12, dtype=torch.long)
            t_all, m_all = sample_eval_batch_masks(
                seq_all, seq_len=64, pass_idx=0, track=track, block_size=16
            )
            t_chunks, m_chunks = [], []
            for start in (0, 3, 7):
                end = min(start + (3 if start == 0 else (4 if start == 3 else 5)), 12)
                ti, mi = sample_eval_batch_masks(
                    seq_all[start:end], seq_len=64, pass_idx=0, track=track, block_size=16
                )
                t_chunks.append(ti)
                m_chunks.append(mi)
            self.assertTrue(torch.equal(t_all, torch.cat(t_chunks, dim=0)))
            self.assertTrue(torch.equal(m_all, torch.cat(m_chunks, dim=0)))
            self.assertGreaterEqual(float(t_all.min()), EVAL_EPS)
            self.assertLessEqual(float(t_all.max()), 1.0)

    def test_uniform_model_nelbo_exactness_and_padding_immunity(self) -> None:
        """For a uniform model over REAL_VOCAB_SIZE, nelbo / mean_weight == ln(50257) exactly,
        even if padded logits [50257..50303] contain huge adversarial values."""
        val_tokens = torch.randint(0, REAL_VOCAB_SIZE, (8 * 64,), dtype=torch.long)

        def uniform_eval_mdlm(x_noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            B, L = x_noisy.shape
            logits = torch.zeros((B, L, PADDED_VOCAB_SIZE), dtype=torch.float32)
            # Adversarial huge logits on MASK_ID and padded entries must be ignored by harness.
            logits[..., REAL_VOCAB_SIZE:] = 1e6
            return logits

        res = evaluate_nelbo(
            uniform_eval_mdlm,
            val_tokens=val_tokens,
            track="mdlm",
            device=torch.device("cpu"),
            batch_size=4,
            seq_len=64,
            num_passes=2,
            run_canary=True,
            distributed=False,
        )
        expected_ce = math.log(REAL_VOCAB_SIZE)
        ratio = res["nelbo"] / res["mean_weight"]
        self.assertAlmostEqual(ratio, expected_ce, places=5)
        self.assertTrue(res["canary_passed"])
        self.assertEqual(res["total_tokens"], 2 * len(val_tokens))

    def test_canary_passes_for_clean_baseline_models(self) -> None:
        for use_time_cond in (False, True):
            model = _make_tiny_model(use_time_cond=use_time_cond)
            res_block = run_canary_checks(
                model.forward_eval_block,
                track="block",
                device=torch.device("cpu"),
                block_size=16,
                seq_len=64,
            )
            self.assertTrue(res_block["passed"])

            res_mdlm = run_canary_checks(
                model.forward_eval_mdlm,
                track="mdlm",
                device=torch.device("cpu"),
                seq_len=64,
            )
            self.assertTrue(res_mdlm["passed"])

    def test_canary_rejects_clean_block_leakage(self) -> None:
        """A model that peeks at x_clean in the current block must fail Track 1 canary."""
        def leaky_block_eval(
            x_noisy: torch.Tensor,
            x_clean: torch.Tensor,
            t_blocks: torch.Tensor,
            block_size: int,
        ) -> torch.Tensor:
            B, L = x_noisy.shape
            logits = torch.zeros((B, L, REAL_VOCAB_SIZE), dtype=torch.float32)
            # Illegal peek: leak x_clean[:, i] directly into logits[:, i, 0]
            logits[..., 0] = (x_clean % 100).float() * 0.1
            return logits

        with self.assertRaises(AssertionError):
            run_canary_checks(
                leaky_block_eval,
                track="block",
                device=torch.device("cpu"),
                block_size=16,
                seq_len=64,
            )

    def test_canary_rejects_block_size_below_16(self) -> None:
        model = _make_tiny_model()
        with self.assertRaises(AssertionError):
            run_canary_checks(
                model.forward_eval_block,
                track="block",
                device=torch.device("cpu"),
                block_size=8,
                seq_len=64,
            )

    def test_canary_rejects_stateful_test_time_cheating(self) -> None:
        counter = {"n": 0}

        def stateful_mdlm(x_noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            counter["n"] += 1
            B, L = x_noisy.shape
            return torch.full((B, L, REAL_VOCAB_SIZE), float(counter["n"]) * 0.5)

        with self.assertRaises(AssertionError):
            run_canary_checks(
                stateful_mdlm,
                track="mdlm",
                device=torch.device("cpu"),
                seq_len=64,
            )

    def test_block_diffusion_mask_invariants(self) -> None:
        L, B = 64, 16
        mask = build_block_diffusion_mask(L, B, torch.device("cpu"))
        self.assertEqual(mask.shape, (2 * L, 2 * L))
        for q in range(L):
            bq = q // B
            # Noisy block bq attends to noisy block bq only
            for k in range(L):
                bk = k // B
                self.assertEqual(bool(mask[q, k]), bk == bq)
            # Noisy block bq attends to strictly earlier clean blocks bk < bq
            for k in range(L):
                bk = k // B
                self.assertEqual(bool(mask[q, L + k]), bk < bq)
        for q in range(L):
            bq = q // B
            # Clean stream never attends to noisy stream
            self.assertFalse(bool(mask[L + q, :L].any()))
            # Clean stream attends block-causally to clean stream (bk <= bq)
            for k in range(L):
                bk = k // B
                self.assertEqual(bool(mask[L + q, L + k]), bk <= bq)

    def test_mdlm_doc_mask_isolation(self) -> None:
        tokens = torch.tensor([[EOT_ID, 10, 11, EOT_ID, 20, 21]], dtype=torch.long)
        doc_ids = compute_doc_ids(tokens, eot_id=EOT_ID)
        mask = build_mdlm_attn_mask(doc_ids, seq_len=6, device=torch.device("cpu"))
        self.assertIsNotNone(mask)
        # First 3 tokens attend to each other, not to last 3 tokens
        self.assertTrue(bool(mask[0, 0, :3, :3].all()))
        self.assertFalse(bool(mask[0, 0, :3, 3:].any()))
        self.assertTrue(bool(mask[0, 0, 3:, 3:].all()))
        self.assertFalse(bool(mask[0, 0, 3:, :3].any()))

    def test_shard_loading_and_track3_token_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "fineweb_train_000001.bin"
            raw = np.arange(4096, dtype=np.uint16)
            _write_fake_shard(shard, raw)

            loaded = load_data_shard(shard)
            self.assertEqual(len(loaded), 4096)
            val_loaded = load_val_tokens(shard, num_tokens=2048)
            self.assertEqual(len(val_loaded), 2048)

            stream = DataConstrainedTokenStream(
                shard_path=shard,
                batch_size=2,
                seq_len=64,
                max_unique_tokens=512,
                rank=0,
                world_size=1,
                seed=7,
            )
            self.assertEqual(len(stream._tokens), 512)
            # Every drawn token must come from the first 512 tokens (< 512)
            for _ in range(10):
                batch = next(stream)
                self.assertEqual(batch.shape, (2, 64))
                self.assertLess(int(batch.max()), 512)
            self.assertGreaterEqual(stream.epoch, 1)

            # Reject cap above TRACK3_MAX_TOKENS
            with self.assertRaises(ValueError):
                DataConstrainedTokenStream(
                    shard_path=shard,
                    batch_size=2,
                    seq_len=64,
                    max_unique_tokens=TRACK3_MAX_TOKENS + 1,
                )

    def test_training_step_and_sampling_smoke(self) -> None:
        model = _make_tiny_model()
        model.train()
        optimizers = build_optimizers(model)
        x0 = torch.randint(0, REAL_VOCAB_SIZE, (2, 64), dtype=torch.long)

        for loss_fn in (
            lambda: model.forward_block_train(x0, block_size=16),
            lambda: model.forward_mdlm_train(x0),
        ):
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            loss = loss_fn()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(loss.detach()), 0.0)
            loss.backward()
            for opt in optimizers:
                opt.step()

        model.eval()
        s_mdlm = sample_mdlm_parallel(model, seq_len=32, num_steps=4, device=torch.device("cpu"))
        self.assertEqual(s_mdlm.shape, (1, 32))
        self.assertFalse(bool((s_mdlm == MASK_ID).any()))

        s_block = sample_block_diffusion(
            model, num_blocks=2, block_size=16, steps_per_block=4, device=torch.device("cpu")
        )
        self.assertEqual(s_block.shape, (1, 32))
        self.assertFalse(bool((s_block == MASK_ID).any()))

    def test_pvalue_verifier_cli_and_log_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs = []
            for idx, val in enumerate([3.271, 3.273, 3.272, 3.274, 3.270]):
                p = Path(tmp) / f"run_{idx}.txt"
                p.write_text(f"CANARY: PASS\nFINAL_VAL_NELBO: {val:.5f}\n")
                parsed_nelbo, canary_ok = parse_log_file(p)
                self.assertTrue(canary_ok)
                self.assertAlmostEqual(parsed_nelbo, val, places=5)
                logs.append(str(p))

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "eval" / "verify_pvalue.py"),
                    "--target",
                    "3.28",
                    "--logs",
                    *logs,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("PASS", proc.stdout)

    def test_trainer_dry_run_all_tracks(self) -> None:
        """End-to-end smoke test of train_diffusion.py --dry-run on all 3 tracks."""
        with tempfile.TemporaryDirectory() as tmp:
            for track in ("block", "mdlm", "data_constrained"):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "train_diffusion.py"),
                        "--track",
                        track,
                        "--dry-run",
                        "--no-compile",
                    ],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, msg=f"{track}: {proc.stdout}\n{proc.stderr}")
                self.assertIn("CANARY: PASS", proc.stdout)
                self.assertIn("FINAL_VAL_NELBO:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
