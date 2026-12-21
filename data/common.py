"""Shared helpers for the data pipeline: tokenizer, shard writer, quality filters."""

import os
import re
import unicodedata
from pathlib import Path

import numpy as np

EOT = 50256  # GPT-2 <|endoftext|>; appended AFTER every document (same everywhere)
_enc = None


def get_encoder():
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("gpt2")
    return _enc


def encode_doc(text: str) -> np.ndarray:
    ids = get_encoder().encode_ordinary(text)
    ids.append(EOT)
    return np.asarray(ids, dtype=np.uint16)


class ShardWriter:
    """Writes a flat uint16 token stream as <prefix>_0000.bin, _0001.bin, ...
    Each shard is ~shard_tokens long. Files are raw uint16 (np.memmap-able)."""

    def __init__(self, out_dir, prefix, shard_tokens=100_000_000):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix, self.shard_tokens = prefix, shard_tokens
        self.buf, self.n_buf, self.idx, self.total = [], 0, 0, 0

    def add(self, ids: np.ndarray):
        self.buf.append(ids)
        self.n_buf += len(ids)
        self.total += len(ids)
        if self.n_buf >= self.shard_tokens:
            self.flush()

    def flush(self):
        if not self.n_buf:
            return
        arr = np.concatenate(self.buf)
        path = self.out_dir / f"{self.prefix}_{self.idx:04d}.bin"
        arr.tofile(path)
        print(f"  wrote {path} ({len(arr)/1e6:.1f}M tokens, running total {self.total/1e6:.1f}M)", flush=True)
        self.buf, self.n_buf = [], 0
        self.idx += 1

    def close(self):
        self.flush()
        return self.total


# ---------------------------------------------------------------- cleaning

_WS = re.compile(r"[ \t]+")
_MANY_NL = re.compile(r"\n{3,}")
_SCANNER = re.compile(r"scanned\s*(?:by|with)?\s*(?:camscanner|adobe\s*scan|genius\s*scan)", re.I)


def clean_text(text: str, max_line_repeats: int = 2) -> str:
    """NFKC, strip scanner watermarks, drop lines repeated more than
    max_line_repeats times (page headers/footers), collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _SCANNER.sub("", text)
    lines = [_WS.sub(" ", l).strip() for l in text.split("\n")]
    seen = {}
    out = []
    for l in lines:
        if len(l) > 8:
            seen[l] = seen.get(l, 0) + 1
            if seen[l] > max_line_repeats:
                continue
        out.append(l)
    return _MANY_NL.sub("\n\n", "\n".join(out)).strip()


def quality_stats(text: str) -> dict:
    n = max(1, len(text))
    letters = sum(c.isalpha() for c in text)
    ascii_letters = sum(("a" <= c <= "z") or ("A" <= c <= "Z") for c in text)
    words = text.split()
    nw = max(1, len(words))
    # OCR garbage shows up as very short/very long "words" and mixed junk
    weird = sum(1 for w in words if len(w) > 25 or (len(w) > 3 and not any(ch.isalpha() for ch in w)))
    lines = [l for l in text.split("\n") if l.strip()]
    return {
        "chars": len(text),
        "alpha_frac": letters / n,
        "ascii_letter_frac": ascii_letters / max(1, letters),   # ~English-ness
        "mean_word_len": sum(map(len, words)) / nw,
        "weird_word_frac": weird / nw,
        "short_line_frac": sum(1 for l in lines if len(l) < 20) / max(1, len(lines)),
    }


def passes_quality(text: str, min_chars=500) -> tuple[bool, str]:
    s = quality_stats(text)
    if s["chars"] < min_chars:
        return False, "too_short"
    if s["ascii_letter_frac"] < 0.90:
        return False, "not_english"
    if s["alpha_frac"] < 0.60:
        return False, "low_alpha"
    if not (3.0 <= s["mean_word_len"] <= 9.0):
        return False, "word_len"
    if s["weird_word_frac"] > 0.08:
        return False, "ocr_noise"
    if s["short_line_frac"] > 0.70:
        return False, "fragmented"
    return True, "ok"


GST_PATTERNS = re.compile(
    r"goods\s+and\s+services\s+tax|\bc\.?g\.?s\.?t\b|\bi\.?g\.?s\.?t\b|\bs\.?g\.?s\.?t\b|"
    r"input\s+tax\s+credit|\bgstin\b|\bgstr-?\s?\d|advance\s+ruling|"
    r"central\s+goods\s+and\s+services|e-way\s+bill|place\s+of\s+supply",
    re.I,
)


def gst_score(text: str) -> int:
    """Number of GST-specific phrases (cheap relevance signal)."""
    return len(GST_PATTERNS.findall(text))


def env_int(name, default):
    return int(os.environ.get(name, default))
