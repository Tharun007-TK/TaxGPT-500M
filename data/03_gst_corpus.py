"""
Step 5c: build the GST buckets from every GST source you have.

Inputs (any mix):
  * your published HF corpus  (Tharun007/gst-rulings-corpus: AAR rulings + circulars)
  * jsonl files with {"doc_id","source_type","text", optional "was_ocr","meta"}:
      - court_gst.jsonl from step 5b
      - processed/*.jsonl from data/scrapers/extract_corpus.py
        run over newly scraped PDFs (Acts, Rules, notifications, council minutes...)

    python data/03_gst_corpus.py --out /data/shards \
        --jsonl /data/gst_raw/court_gst.jsonl /data/gst_raw/new_docs.jsonl

Outputs:
  <out>/gst/{train,val}_*.bin      all GST text            (5% of the main mix)
  <out>/gst_hq/train_*.bin         statutes/rules/notifications/circulars,
                                   non-OCR only            (used in the anneal)
  <out>/gst_docs/{train,val}.jsonl cleaned docs (memorisation test, SFT, RAG later)
  <out>/gst_docs/stats.json

Validation = half of the documents dated in --val-years (default 2025, 2026), so
validation measures generalisation to *new* law, not recall of templates.
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from common import ShardWriter, clean_text, encode_doc, passes_quality  # noqa: E402

HQ_SOURCES = {"bare_acts", "acts", "rules", "notifications", "rate_notifications",
              "circulars", "council_minutes", "instructions", "orders"}
YEAR_RE = re.compile(r"(?:dated?[_\s-]*\d{1,2}[./_-]\d{1,2}[./_-]|\b)(20[12]\d)\b")


def doc_year(doc):
    meta = doc.get("meta") or {}
    for key in ("year", "decision_date", "date"):
        m = re.search(r"(20[12]\d)", str(meta.get(key) or ""))
        if m:
            return int(m.group(1))
    years = YEAR_RE.findall(doc.get("doc_id", "") + " " + doc["text"][:600])
    return int(years[-1]) if years else None


def load_docs(args):
    docs = []
    if args.hf_dataset:
        from datasets import load_dataset
        for split, ds in load_dataset(args.hf_dataset).items():
            for r in ds:
                docs.append({"doc_id": r["doc_id"], "source_type": r["source_type"],
                             "text": r["text"], "was_ocr": bool(r.get("was_ocr"))})
        print(f"loaded {len(docs):,} docs from {args.hf_dataset}")
    for path in args.jsonl or []:
        n0 = len(docs)
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    r.setdefault("source_type", Path(path).stem)
                    r.setdefault("was_ocr", False)
                    docs.append(r)
        print(f"loaded {len(docs)-n0:,} docs from {path}")
    return docs


def dedup(docs, threshold):
    """Exact (hash) + near-duplicate (MinHash, 5-word shingles) removal."""
    import hashlib
    from datasketch import MinHash, MinHashLSH
    seen, out = set(), []
    for d in docs:
        h = hashlib.sha1(re.sub(r"\s+", " ", d["text"].lower()).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(d)
    n_exact = len(docs) - len(out)
    lsh, kept = MinHashLSH(threshold=threshold, num_perm=128), []
    for i, d in enumerate(out):
        words = d["text"].lower().split()
        mh = MinHash(num_perm=128)
        for j in range(max(1, len(words) - 4)):
            mh.update(" ".join(words[j:j + 5]).encode())
        if lsh.query(mh):
            continue
        lsh.insert(str(i), mh)
        kept.append(d)
    print(f"dedup: -{n_exact} exact, -{len(out)-len(kept)} near-duplicates -> {len(kept):,} docs")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf-dataset", default="Tharun007/gst-rulings-corpus", help="'' to skip")
    ap.add_argument("--jsonl", nargs="*")
    ap.add_argument("--val-years", default="2025,2026")
    ap.add_argument("--val-share-of-recent", type=float, default=0.5)
    ap.add_argument("--near-dup", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)

    raw = load_docs(args)
    reasons, docs = Counter(), []
    for d in raw:
        d["text"] = clean_text(d["text"])
        # stricter on OCR'd text; statutes/notifications can be short
        ok, why = passes_quality(d["text"], min_chars=300 if not d.get("was_ocr") else 800)
        reasons[why] += 1
        if ok:
            docs.append(d)
    print("quality filter:", dict(reasons))
    docs = dedup(docs, args.near_dup)

    val_years = {int(y) for y in args.val_years.split(",") if y}
    train_docs, val_docs = [], []
    for d in docs:
        d["year"] = doc_year(d)
        if d["year"] in val_years and rng.random() < args.val_share_of_recent:
            val_docs.append(d)
        else:
            train_docs.append(d)
    if len(val_docs) < max(5, len(docs) // 100):  # (almost) no dated docs -> random 5%
        rng.shuffle(docs)
        k = max(20, len(docs) // 20)
        val_docs, train_docs = docs[:k], docs[k:]
        print("WARNING: few dated docs; using a random 5% validation split")

    gst_tr = ShardWriter(out / "gst", "train")
    gst_va = ShardWriter(out / "gst", "val")
    hq = ShardWriter(out / "gst_hq", "train")
    docs_dir = out / "gst_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    src_tokens = Counter()
    for split, items, writer in (("train", train_docs, gst_tr), ("val", val_docs, gst_va)):
        rng.shuffle(items)
        with open(docs_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for d in items:
                ids = encode_doc(d["text"])
                writer.add(ids)
                if split == "train":
                    src_tokens[d["source_type"]] += len(ids)
                    if d["source_type"] in HQ_SOURCES and not d.get("was_ocr"):
                        hq.add(ids)
                f.write(json.dumps({k: d.get(k) for k in ("doc_id", "source_type", "year", "was_ocr", "text")},
                                   ensure_ascii=False) + "\n")
    stats = {"train_docs": len(train_docs), "val_docs": len(val_docs),
             "train_tokens": gst_tr.close(), "val_tokens": gst_va.close(), "hq_tokens": hq.close(),
             "train_tokens_by_source": dict(src_tokens), "quality_filter": dict(reasons)}
    (docs_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    if stats["hq_tokens"] == 0:
        print("NOTE: gst_hq is empty -- add Acts/Rules/notifications (step 5d) before the full run.")


if __name__ == "__main__":
    main()
