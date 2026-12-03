"""Core package for the Diffusion-NanoGPT speedrun benchmark."""

from __future__ import annotations

# Locked benchmark constants (must match eval/harness.py identically).
REAL_VOCAB_SIZE = 50257
MASK_ID = 50257
PADDED_VOCAB_SIZE = 50304
EOT_ID = 50256
VAL_TOKENS = 20 * 524288  # 10,485,760 tokens
VAL_SEQ_LEN = 1024
EVAL_EPS = 1e-3
MIN_BLOCK_SIZE = 16
TRACK3_MAX_TOKENS = 20_000_000

from .attention import (
    HAS_FLEX_ATTENTION,
    build_block_diffusion_mask,
    build_mdlm_attn_mask,
    get_block_diffusion_mask,
)
from .data import (
    DataConstrainedTokenStream,
    DistributedTokenStream,
    compute_doc_ids,
    load_data_shard,
)
from .model import DiffusionConfig, DiffusionGPT
from .optimizer import Muon, build_optimizers
from .sampling import sample_block_diffusion, sample_mdlm_parallel

__all__ = [
    "REAL_VOCAB_SIZE",
    "MASK_ID",
    "PADDED_VOCAB_SIZE",
    "EOT_ID",
    "VAL_TOKENS",
    "VAL_SEQ_LEN",
    "EVAL_EPS",
    "MIN_BLOCK_SIZE",
    "TRACK3_MAX_TOKENS",
    "HAS_FLEX_ATTENTION",
    "build_block_diffusion_mask",
    "build_mdlm_attn_mask",
    "get_block_diffusion_mask",
    "DataConstrainedTokenStream",
    "DistributedTokenStream",
    "compute_doc_ids",
    "load_data_shard",
    "DiffusionConfig",
    "DiffusionGPT",
    "Muon",
    "build_optimizers",
    "sample_block_diffusion",
    "sample_mdlm_parallel",
]
