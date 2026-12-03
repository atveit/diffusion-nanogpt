"""FineWeb10B token shard loading, document boundary IDs, and track dataloaders."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist

EOT_ID = 50256
TRACK3_MAX_TOKENS = 20_000_000
FINEWEB_MAGIC = 20240520
FINEWEB_VERSION = 1
HEADER_INT32_COUNT = 256


def _get_dist_info(
    rank: int | None = None, world_size: int | None = None
) -> tuple[int, int]:
    """Resolve (rank, world_size) cleanly whether torch.distributed is active or not."""
    if rank is not None and world_size is not None:
        return rank, world_size
    if dist.is_available() and dist.is_initialized():
        return (
            dist.get_rank() if rank is None else rank,
            dist.get_world_size() if world_size is None else world_size,
        )
    return (0 if rank is None else rank), (1 if world_size is None else world_size)


def _glob_files(filename_pattern: str | Path) -> list[Path]:
    """Resolve both relative and absolute glob patterns into sorted file paths."""
    pattern_str = str(filename_pattern)
    p = Path(pattern_str)
    if p.is_absolute():
        return sorted(p.parent.glob(p.name))
    return sorted(Path.cwd().glob(pattern_str))


def load_data_shard(path: Path | str) -> torch.Tensor:
    """Load a FineWeb10B binary `.bin` shard as a 1D `torch.uint16` tensor.

    Validates the 256-int32 header (`magic == 20240520`, `version == 1`) and
    verifies the byte length matches `2 * num_tokens`.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Data shard not found: {file_path}")

    header = torch.from_file(
        str(file_path), shared=False, size=HEADER_INT32_COUNT, dtype=torch.int32
    )
    magic = int(header[0].item())
    version = int(header[1].item())
    num_tokens = int(header[2].item())
    if magic != FINEWEB_MAGIC:
        raise ValueError(
            f"Magic number mismatch in {file_path}: expected {FINEWEB_MAGIC}, got {magic}"
        )
    if version != FINEWEB_VERSION:
        raise ValueError(
            f"Unsupported shard version in {file_path}: expected {FINEWEB_VERSION}, got {version}"
        )
    if num_tokens <= 0:
        raise ValueError(f"Invalid num_tokens={num_tokens} in {file_path}")

    pin = torch.cuda.is_available()
    tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=pin)
    with file_path.open("rb", buffering=0) as f:
        f.seek(HEADER_INT32_COUNT * 4)
        nbytes = f.readinto(tokens.numpy())
    if nbytes != 2 * num_tokens:
        raise ValueError(
            f"Token byte count mismatch in {file_path}: expected {2 * num_tokens}, read {nbytes}"
        )
    return tokens


def compute_doc_ids(tokens: torch.Tensor, eot_id: int = EOT_ID) -> torch.Tensor:
    """Compute monotonic per-sequence document IDs from `<|endoftext|>` boundaries.

    FineWeb10B shards delimit documents with `EOT_ID = 50256` at each document
    boundary. Each occurrence of `eot_id` increments the document counter along
    the sequence dimension (`dim=-1`), so two tokens belong to the same document
    iff they share the same document ID.
    """
    return (tokens == eot_id).to(dtype=torch.int32).cumsum(dim=-1)


class DistributedTokenStream:
    """Streaming FineWeb token loader for Track 1 (Block) and Track 2 (MDLM).

    Works identically with 1..N DDP ranks and when `torch.distributed` is not
    initialized. Each call to `next(stream)` returns a `(local_batch_size, seq_len)`
    `int64` tensor placed on `device`, where `local_batch_size = batch_size // world_size`.
    """

    def __init__(
        self,
        filename_pattern: str | Path,
        batch_size: int,
        seq_len: int = 1024,
        device: torch.device | str = "cpu",
        rank: int | None = None,
        world_size: int | None = None,
        loop: bool = True,
    ) -> None:
        self.files = _glob_files(filename_pattern)
        if not self.files:
            raise FileNotFoundError(
                f"No data shards matched pattern: {filename_pattern}"
            )
        self.rank, self.world_size = _get_dist_info(rank, world_size)
        if batch_size <= 0 or batch_size % self.world_size != 0:
            raise ValueError(
                f"Global batch_size ({batch_size}) must be positive and divisible "
                f"by world_size ({self.world_size})"
            )
        self.global_batch_size = batch_size
        self.local_batch_size = batch_size // self.world_size
        self.seq_len = seq_len
        self.device = torch.device(device)
        self.loop = loop

        self.global_tokens_per_step = self.global_batch_size * self.seq_len
        self.local_tokens_per_step = self.local_batch_size * self.seq_len

        self._file_idx = 0
        self._tokens = load_data_shard(self.files[self._file_idx])
        self._pos = 0
        self.total_tokens_served = 0

    def reset(self) -> None:
        """Reset stream back to the start of the first shard."""
        self._file_idx = 0
        self._tokens = load_data_shard(self.files[self._file_idx])
        self._pos = 0
        self.total_tokens_served = 0

    def _advance_shard(self) -> None:
        self._file_idx += 1
        if self._file_idx >= len(self.files):
            if not self.loop:
                raise StopIteration("Exhausted all data shards")
            self._file_idx = 0
        self._tokens = load_data_shard(self.files[self._file_idx])
        self._pos = 0

    def __iter__(self) -> Iterator[torch.Tensor]:
        return self

    def __next__(self) -> torch.Tensor:
        if self._pos + self.global_tokens_per_step > len(self._tokens):
            self._advance_shard()
            if self.global_tokens_per_step > len(self._tokens):
                raise ValueError(
                    f"Shard {self.files[self._file_idx]} has {len(self._tokens)} tokens, "
                    f"fewer than global_tokens_per_step={self.global_tokens_per_step}"
                )

        start = self._pos + self.rank * self.local_tokens_per_step
        end = start + self.local_tokens_per_step
        buf = self._tokens[start:end]
        self._pos += self.global_tokens_per_step
        self.total_tokens_served += self.global_tokens_per_step

        non_blocking = self.device.type == "cuda"
        return (
            buf.to(device=self.device, dtype=torch.long, non_blocking=non_blocking)
            .view(self.local_batch_size, self.seq_len)
        )


class DataConstrainedTokenStream:
    """Track 3 dataloader strictly capped to the first `<= 20,000,000` tokens.

    Loads ONLY `tokens[:max_unique_tokens]` from `fineweb_train_000001.bin` (never
    retaining or indexing beyond token index `max_unique_tokens - 1`), and iterates
    over deterministic shuffled multi-epoch views of those fixed unique tokens.
    """

    def __init__(
        self,
        shard_path: str | Path,
        batch_size: int,
        seq_len: int = 1024,
        max_unique_tokens: int = TRACK3_MAX_TOKENS,
        device: torch.device | str = "cpu",
        seed: int = 1337,
        rank: int | None = None,
        world_size: int | None = None,
        random_epoch_offset: bool = True,
    ) -> None:
        if max_unique_tokens <= 0 or max_unique_tokens > TRACK3_MAX_TOKENS:
            raise ValueError(
                f"Track 3 max_unique_tokens must be in (0, {TRACK3_MAX_TOKENS}], "
                f"got {max_unique_tokens}"
            )
        self.rank, self.world_size = _get_dist_info(rank, world_size)
        if batch_size <= 0 or batch_size % self.world_size != 0:
            raise ValueError(
                f"Global batch_size ({batch_size}) must be positive and divisible "
                f"by world_size ({self.world_size})"
            )

        self.shard_path = Path(shard_path)
        self.global_batch_size = batch_size
        self.local_batch_size = batch_size // self.world_size
        self.seq_len = seq_len
        self.max_unique_tokens = max_unique_tokens
        self.device = torch.device(device)
        self.seed = seed
        self.random_epoch_offset = random_epoch_offset

        # Strictly slice and discard all tokens beyond `max_unique_tokens`.
        # Store as int32 (80 MB for 20M tokens) so fancy CPU indexing works across PyTorch builds.
        full_tokens = load_data_shard(self.shard_path)
        if len(full_tokens) < max_unique_tokens:
            raise ValueError(
                f"Shard {self.shard_path} only has {len(full_tokens)} tokens, "
                f"fewer than requested max_unique_tokens={max_unique_tokens}"
            )
        self._tokens = full_tokens[:max_unique_tokens].to(dtype=torch.int32)
        del full_tokens
        assert len(self._tokens) <= TRACK3_MAX_TOKENS
        self.unique_tokens = len(self._tokens)

        self.epoch = 0
        self.total_tokens_served = 0
        self._cursor = 0
        self._epoch_seqs: torch.Tensor
        self._perm: torch.Tensor
        self._start_new_epoch(epoch_idx=0)

    def _start_new_epoch(self, epoch_idx: int) -> None:
        """Deterministically partition and shuffle sequences strictly inside `self._tokens`."""
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + epoch_idx * 1_000_003)

        if self.random_epoch_offset and self.unique_tokens >= 2 * self.seq_len:
            offset = int(torch.randint(0, self.seq_len, (1,), generator=g).item())
        else:
            offset = 0

        usable = ((self.unique_tokens - offset) // self.seq_len) * self.seq_len
        num_seqs = usable // self.seq_len
        if num_seqs < self.global_batch_size:
            raise ValueError(
                f"Not enough sequences ({num_seqs}) for global batch_size={self.global_batch_size}"
            )
        # Keep a clean integer number of global batches per epoch.
        num_full_batches = num_seqs // self.global_batch_size
        usable_seqs = num_full_batches * self.global_batch_size
        self._epoch_seqs = self._tokens[offset : offset + usable_seqs * self.seq_len].view(
            usable_seqs, self.seq_len
        )
        self._perm = torch.randperm(usable_seqs, generator=g)
        self._cursor = 0

    @property
    def epochs_seen(self) -> float:
        """Exact fractional epochs seen across the unique token budget."""
        return self.total_tokens_served / float(self.unique_tokens)

    def reset(self) -> None:
        """Reset multi-epoch stream to epoch 0."""
        self.epoch = 0
        self.total_tokens_served = 0
        self._start_new_epoch(epoch_idx=0)

    def __iter__(self) -> Iterator[torch.Tensor]:
        return self

    def __next__(self) -> torch.Tensor:
        if self._cursor + self.global_batch_size > len(self._perm):
            self.epoch += 1
            self._start_new_epoch(epoch_idx=self.epoch)

        start = self._cursor + self.rank * self.local_batch_size
        end = start + self.local_batch_size
        seq_indices = self._perm[start:end]
        batch = self._epoch_seqs[seq_indices]

        self._cursor += self.global_batch_size
        self.total_tokens_served += self.global_batch_size * self.seq_len

        non_blocking = self.device.type == "cuda"
        return batch.to(device=self.device, dtype=torch.long, non_blocking=non_blocking)
