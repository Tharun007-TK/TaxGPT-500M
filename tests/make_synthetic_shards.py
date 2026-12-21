"""Fake token shards so you can test train/export/eval on a laptop with no data or GPU.
    python tests/make_synthetic_shards.py && python train/train.py --config train/configs/tiny-cpu.json
"""
import os
import numpy as np

rng = np.random.default_rng(0)
for bucket, n in [("fineweb", 300_000), ("legal", 100_000), ("gst", 60_000), ("gst_hq", 30_000)]:
    d = f"local_test/shards/{bucket}"
    os.makedirs(d, exist_ok=True)
    vocab = rng.integers(0, 50000, size=200)
    sents = [rng.choice(vocab, size=rng.integers(5, 15)) for _ in range(50)]

    def stream(N):
        out = []
        while sum(map(len, out)) < N:
            out += [sents[rng.integers(50)], np.array([50256])]
        return np.concatenate(out)[:N].astype(np.uint16)

    stream(n).tofile(f"{d}/train_0000.bin")
    if bucket != "gst_hq":
        stream(20_000).tofile(f"{d}/val_0000.bin")
print("synthetic shards written to local_test/shards/")
