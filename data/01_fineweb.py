"""
Step 5a: FineWeb-Edu -> uint16 token shards (general-English bucket).

    python data/01_fineweb.py --out /data/shards/fineweb --target-tokens 8.5e9

The first --val-tokens go to val_*.bin, the rest to train_*.bin.
~8.5B tokens takes roughly 1.5-3 h on a 32-vCPU instance; output ~17 GB.
Safe to re-run: it starts over (delete the folder first).
"""

import argparse
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import ShardWriter, encode_doc  # noqa: E402


def _encode(text):
    return encode_doc(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="sample-10BT")
    ap.add_argument("--target-tokens", type=float, default=8.5e9)
    ap.add_argument("--val-tokens", type=float, default=20e6)
    ap.add_argument("--shard-tokens", type=float, default=1e8)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name=args.config, split="train", streaming=True)
    texts = (row["text"] for row in ds)

    val = ShardWriter(args.out, "val", int(args.shard_tokens))
    train = ShardWriter(args.out, "train", int(args.shard_tokens))
    with mp.Pool(args.workers) as pool:
        for ids in pool.imap(_encode, texts, chunksize=64):
            (val if val.total < args.val_tokens else train).add(ids)
            if train.total >= args.target_tokens:
                break
    v, t = val.close(), train.close()
    print(f"DONE fineweb: val={v/1e6:.1f}M train={t/1e9:.2f}B tokens -> {args.out}")


if __name__ == "__main__":
    main()
