"""
Step 5b: Indian court decisions -> (1) legal bucket shards, (2) GST judgment candidates.

Source: huggingface.co/datasets/overthelex/indian-court-decisions (CC-BY-4.0,
text already extracted from the Dattam Labs / AWS Open Data PDFs).

    python data/02_court_decisions.py --out /data/shards/legal \
        --gst-out /data/gst_raw/court_gst.jsonl --legal-tokens 1.0e9

What it does per decision:
  clean (drop repeated header lines, watermarks) -> quality filter (English,
  OCR noise) -> if decided >= 2017 and clearly about GST, save the text to
  --gst-out (goes into the GST bucket in step 5c) -> otherwise, with
  probability --keep-prob, tokenize into the legal bucket until --legal-tokens.
With --scan-all (default) it keeps scanning after the legal budget is full,
only looking for GST judgments (no tokenizing), so you catch every one.
Prints a reject-reason summary at the end -- check it looks sane.
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from common import ShardWriter, clean_text, encode_doc, gst_score, passes_quality  # noqa: E402

GST_MIN_HITS = 4          # phrase hits needed to call a judgment "about GST"


def process(row):
    text = clean_text(row.get("full_text") or "")
    ok, why = passes_quality(text, min_chars=1000)
    if not ok:
        return ("reject", why, None, None)
    year = row.get("year") or 0
    try:
        year = int(year)
    except (TypeError, ValueError):
        year = 0
    hits = gst_score(text)
    if year >= 2017 and hits >= GST_MIN_HITS:
        meta = {k: row.get(k) for k in ("cnr", "court_name", "title", "year", "decision_date")}
        meta["decision_date"] = str(meta.get("decision_date") or "")
        return ("gst", "ok", text, meta)
    return ("legal", "ok", text, None)


def rows(config, split, seed):
    from datasets import load_dataset
    ds = load_dataset("overthelex/indian-court-decisions", config, split=split, streaming=True)
    return ds.shuffle(seed=seed, buffer_size=5_000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="legal bucket shard dir")
    ap.add_argument("--gst-out", required=True, help="jsonl for GST-related judgments")
    ap.add_argument("--legal-tokens", type=float, default=1.0e9)
    ap.add_argument("--val-tokens", type=float, default=10e6)
    ap.add_argument("--keep-prob", type=float, default=0.25, help="spread the sample across courts/years")
    ap.add_argument("--scan-all", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--configs", default="supreme_court,high_courts")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=0, help="stop after N rows per config (testing)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.gst_out)), exist_ok=True)
    rng = random.Random(args.seed)
    train = ShardWriter(args.out, "train", 100_000_000)
    val = ShardWriter(args.out, "val", 100_000_000)
    stats = Counter()
    n_gst = 0

    with open(args.gst_out, "w", encoding="utf-8") as gst_f, mp.Pool(args.workers) as pool:
        # validation first (from the dataset's own validation split => no doc overlap)
        for config in args.configs.split(","):
            if val.total >= args.val_tokens:
                break
            it = rows(config, "validation", args.seed)
            for i, (kind, why, text, _) in enumerate(pool.imap(process, it, chunksize=32)):
                if kind == "legal":
                    val.add(encode_doc(text))
                if val.total >= args.val_tokens or (args.limit and i + 1 >= args.limit):
                    break

        for config in args.configs.split(","):
            it = rows(config, "train", args.seed)
            for i, (kind, why, text, meta) in enumerate(pool.imap(process, it, chunksize=32)):
                stats[f"{kind}:{why}"] += 1
                if kind == "gst":
                    gst_f.write(json.dumps({"doc_id": f"court__{meta.get('cnr') or i}",
                                            "source_type": "court_gst", "text": text,
                                            "meta": meta}, ensure_ascii=False) + "\n")
                    n_gst += 1
                elif kind == "legal" and train.total < args.legal_tokens and rng.random() < args.keep_prob:
                    train.add(encode_doc(text))
                if (i + 1) % 100_000 == 0:
                    print(f"[{config}] {i+1:,} rows | legal {train.total/1e6:.0f}M tok | gst docs {n_gst:,}", flush=True)
                if train.total >= args.legal_tokens and not args.scan_all:
                    break
                if args.limit and i + 1 >= args.limit:
                    break

    t, v = train.close(), val.close()
    print(f"DONE legal: train={t/1e6:.0f}M val={v/1e6:.1f}M tokens; GST judgments saved: {n_gst:,}")
    print("Row outcomes:", dict(stats.most_common()))


if __name__ == "__main__":
    main()
