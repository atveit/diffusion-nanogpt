"""Download FineWeb10B GPT-2 tokenized shards from Hugging Face (`kjj0/fineweb10B-gpt2`).

Downloads `fineweb_val_000000.bin` and `fineweb_train_000001.bin` .. `fineweb_train_<N>.bin`
into `data/fineweb10B/`.

Usage:
    python data/cached_fineweb10B.py        # full 103 train shards (~10.3B tokens) + val
    python data/cached_fineweb10B.py 9      # first 9 train shards (~900M tokens) + val
    python data/cached_fineweb10B.py 1      # first 1 train shard (sufficient for Track 3) + val
"""

import os
import sys

from huggingface_hub import hf_hub_download


def get(fname: str) -> str:
    """Download a single FineWeb10B shard into `data/fineweb10B/` if not already cached."""
    local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fineweb10B")
    os.makedirs(local_dir, exist_ok=True)
    local_path = os.path.join(local_dir, fname)
    if not os.path.exists(local_path):
        hf_hub_download(
            repo_id="kjj0/fineweb10B-gpt2",
            filename=fname,
            repo_type="dataset",
            local_dir=local_dir,
        )
    return local_path


def main() -> None:
    get("fineweb_val_%06d.bin" % 0)
    num_chunks = 103  # full fineweb10B; each train chunk is 100M tokens
    if len(sys.argv) >= 2:  # optional argument to download fewer shards
        num_chunks = int(sys.argv[1])
    for i in range(1, num_chunks + 1):
        get("fineweb_train_%06d.bin" % i)


if __name__ == "__main__":
    main()
