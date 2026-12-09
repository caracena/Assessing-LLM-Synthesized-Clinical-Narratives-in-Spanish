"""Shared helpers for the complementary experiments (revision, Nov 2026).

Everything here is CPU-only and has no deep-learning dependencies, so the
audit scripts can run on a laptop.
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

_WORD_RE = re.compile(r"\w+", re.UNICODE)


# --------------------------------------------------------------------------
# Text normalisation and shingling
# --------------------------------------------------------------------------

def word_tokens(text: str) -> List[str]:
    """Lower-cased alphanumeric tokens (masking placeholders such as
    ``__Occupation__`` become the single token ``__occupation__``)."""
    return _WORD_RE.findall(text.lower())


def shingles(text: str, n: int = 8) -> set:
    toks = word_tokens(text)
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def normalized(text: str) -> str:
    return " ".join(word_tokens(text))


class ShingleIndex:
    """Inverted index of word n-gram shingles for near-duplicate search."""

    def __init__(self, n: int = 8):
        self.n = n
        self.inv: Dict[str, set] = defaultdict(set)
        self.ids: List[str] = []
        self.norm: Dict[str, str] = {}

    def add(self, doc_id: str, text: str) -> None:
        self.ids.append(doc_id)
        self.norm[normalized(text)] = doc_id
        for s in shingles(text, self.n):
            self.inv[s].add(doc_id)

    def best_match(self, text: str) -> Tuple[Optional[str], float, bool]:
        """Return (best_doc_id, containment of ``text`` in that doc, exact_match).

        Containment = |shingles(text) & shingles(doc)| / |shingles(text)|.
        """
        sh = shingles(text, self.n)
        if not sh:
            return None, 0.0, False
        counts: Counter = Counter()
        for s in sh:
            for d in self.inv.get(s, ()):
                counts[d] += 1
        exact = normalized(text) in self.norm
        if not counts:
            return (self.norm.get(normalized(text)) if exact else None), (1.0 if exact else 0.0), exact
        best, c = counts.most_common(1)[0]
        return best, c / len(sh), exact


# --------------------------------------------------------------------------
# BRAT reading (CRLF-safe)
# --------------------------------------------------------------------------

def read_text_exact(path: str) -> str:
    """Read a text file WITHOUT newline translation.

    BRAT offsets count every character, including ``\\r``. Python's default
    ``open()`` converts ``\\r\\n`` to ``\\n`` and shifts every later offset;
    on the ACHS corpus this misaligns 86% of the entities.
    """
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def parse_brat_ann(ann_path: str) -> List[Tuple[int, int, str, str]]:
    """Return sorted (start, end, type, surface) for T-lines; discontinuous
    spans keep their first fragment (same convention as finetune_eval.py)."""
    spans = []
    with open(ann_path, encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.startswith("T"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            meta = parts[1].split(" ", 1)
            if len(meta) < 2:
                continue
            typ = meta[0]
            try:
                first = meta[1].split(";")[0].split()
                s, e = int(first[0]), int(first[1])
            except (ValueError, IndexError):
                continue
            spans.append((s, e, typ, parts[2]))
    spans.sort(key=lambda x: (x[0], -x[1]))
    return spans


def load_brat_dir(ann_dir: str) -> List[dict]:
    docs = []
    for ann_path in sorted(glob.glob(os.path.join(os.path.expanduser(ann_dir), "*.ann"))):
        txt_path = ann_path[:-4] + ".txt"
        if not os.path.exists(txt_path):
            continue
        text = read_text_exact(txt_path)
        docs.append({
            "name": os.path.basename(txt_path),
            "text": text,
            "spans": parse_brat_ann(ann_path),
        })
    return docs


def span_alignment_report(docs: Sequence[dict]) -> Dict[str, float]:
    """How many annotated spans have a surface string equal to text[start:end]."""
    ok = bad = 0
    for d in docs:
        for s, e, _t, surf in d["spans"]:
            if d["text"][s:e].strip().lower() == surf.strip().lower():
                ok += 1
            else:
                bad += 1
    total = max(ok + bad, 1)
    return {"aligned": ok, "misaligned": bad, "misaligned_rate": bad / total}


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

def load_split(path: str) -> Dict[str, List[str]]:
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        cfg = json.load(f)
    if "folds" in cfg:
        raise ValueError(f"{path} is a k-fold file; pass --fold to select one fold")
    return {k: list(cfg.get(k, [])) for k in ("train", "val", "test")}


def load_fold(path: str, fold: int) -> Dict[str, List[str]]:
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        cfg = json.load(f)
    fd = cfg["folds"][fold]
    return {k: list(fd.get(k, [])) for k in ("train", "val", "test")}


# --------------------------------------------------------------------------
# Seed corpora
# --------------------------------------------------------------------------

def iter_normalized_json(paths: Iterable[str]):
    """Yield (doc_id, text, source) from corpus/por_source/*_normalizado.json."""
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("texts", data) if isinstance(data, dict) else data
        name = Path(p).stem.replace("_normalizado", "")
        for i, it in enumerate(items):
            if isinstance(it, dict):
                txt = it.get("text", "")
                src = it.get("source") or it.get("source_detail") or name
            else:
                txt, src = str(it), name
            if txt and txt.strip():
                yield f"{name}#{i}", txt, src


def iter_txt_dir(d: str):
    for p in sorted(Path(os.path.expanduser(d)).glob("*.txt")):
        yield p.stem, p.read_text(encoding="utf-8", errors="ignore"), Path(d).name


def write_json(path: str, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
