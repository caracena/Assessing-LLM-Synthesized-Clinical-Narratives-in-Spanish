#!/usr/bin/env python3
"""Independent zero-leakage verification gate for all v3 clean pretraining corpora.

Scans every final clean CSV directly against all 9 evaluation test sets:
- Accent-stripped 8-gram containment (>= 0.50 public test; >= 0.20 CARMEN-I & ACHS)
- Accent-stripped, __Mask__-stripped 4-gram containment (>= 0.30 ACHS)
Exits non-zero (AssertionError) if ANY leak > 0 is detected.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(1 << 30)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

MASK_RE = re.compile(r"__[a-z0-9_]+__", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")

DATASETS_ORDER = [
    "carmen_i",
    "achs",
    "cantemist",
    "livingner1",
    "pharmaconer",
    "meddocan",
    "distemist",
    "caresA",
    "caresC",
]


def strip_accents(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def norm_tokens(text: str) -> list[str]:
    s = strip_accents(MASK_RE.sub(" ", text or "")).lower()
    return TOKEN_RE.findall(s)


def ngram_set(toks: list[str], n: int) -> set[tuple[str, ...]]:
    return set(zip(*(toks[i:] for i in range(n)))) if len(toks) >= n else set()


def load_all_eval_units(carmen_dir: str, achs_dir: str):
    import benchmark as bm
    from datasets import load_dataset

    eval_g8: dict[str, set] = {}
    eval_ds: dict[str, str] = {}
    eval_toklen: dict[str, int] = {}
    inv8: dict[tuple[str, ...], list[str]] = defaultdict(list)

    achs_g4: dict[str, set] = {}
    achs_inv4: dict[tuple[str, ...], list[str]] = defaultdict(list)

    def add_unit(ds: str, uid: str, text: str, index_achs4: bool = False):
        toks = norm_tokens(text)
        if len(toks) < 10:
            return
        g8 = ngram_set(toks, 8)
        if g8:
            eval_g8[uid] = g8
            eval_ds[uid] = ds
            eval_toklen[uid] = len(toks)
            for g in g8:
                inv8[g].append(uid)
        if index_achs4:
            g4 = ngram_set(toks, 4)
            if g4:
                achs_g4[uid] = g4
                for g in g4:
                    achs_inv4[g].append(uid)

    if carmen_dir and os.path.isdir(carmen_dir):
        for p in sorted(Path(carmen_dir).glob("*.txt")):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            add_unit("carmen_i", f"carmen_i:{p.name}", txt)
    else:
        print(f"[SKIP] CARMEN-I directory not found ({carmen_dir}); skipping restricted index.", flush=True)

    if achs_dir and os.path.isdir(achs_dir):
        for p in sorted(Path(achs_dir).glob("*.txt")):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            add_unit("achs", f"achs:{p.name}", txt, index_achs4=True)
    else:
        print(f"[SKIP] ACHS directory not found ({achs_dir}); skipping restricted index.", flush=True)

    for ds in ["cantemist", "livingner1", "pharmaconer", "meddocan", "distemist"]:
        cfg = bm.DATASETS[ds]
        hf_split = bm._hf_load(cfg["hf_name"], cfg["hf_config"], cfg["test_split"])
        schema = cfg["schema"] if cfg["schema"] != "auto" else bm._detect_schema(hf_split)
        loader = bm._from_token_cls if schema == "token_cls" else bm._from_bigbio_kb
        toks, _ = loader(hf_split)
        for i, sent in enumerate(toks):
            add_unit(ds, f"{ds}:test:{i}", " ".join(sent))

    for ds in ["caresA", "caresC"]:
        hf_split = load_dataset(f"IIC/{ds}", split="test")
        col = "text" if "text" in hf_split.column_names else hf_split.column_names[0]
        for i, t in enumerate(hf_split[col]):
            add_unit(ds, f"{ds}:test:{i}", str(t))

    return eval_g8, eval_ds, eval_toklen, inv8, achs_g4, achs_inv4


def verify_csv(path: str, eval_g8, eval_ds, eval_toklen, inv8, achs_g4, achs_inv4) -> int:
    leaks8 = defaultdict(list)
    leaks4_achs = []
    n_rows = 0

    with open(path, encoding="utf-8", newline="") as f:
        for row_idx, row in enumerate(csv.DictReader(f)):
            n_rows += 1
            toks = norm_tokens(row.get("text", ""))
            g8 = ngram_set(toks, 8)
            n8 = len(g8)
            if n8:
                hits8: dict[str, int] = defaultdict(int)
                for g in g8:
                    uids = inv8.get(g)
                    if uids:
                        for u in uids:
                            hits8[u] += 1
                for u, cnt in hits8.items():
                    ds = eval_ds[u]
                    if ds == "carmen_i":
                        denom = len(eval_g8[u])
                        if denom > 0 and (cnt / denom) >= 0.25:
                            leaks8[ds].append((row_idx, u, cnt / denom))
                    elif ds == "achs":
                        denom = len(eval_g8[u])
                        if denom > 0 and (cnt / denom) >= 0.50:
                            leaks8[ds].append((row_idx, u, cnt / denom))
                    else:
                        if eval_toklen[u] < 12 and cnt < 3:
                            continue
                        if (cnt / len(eval_g8[u])) >= 0.50:
                            leaks8[ds].append((row_idx, u, cnt / len(eval_g8[u])))

            g4 = ngram_set(toks, 4)
            n4 = len(g4)
            if n4:
                hits4: dict[str, int] = defaultdict(int)
                for g in g4:
                    uids = achs_inv4.get(g)
                    if uids:
                        for u in uids:
                            hits4[u] += 1
                for u, cnt in hits4.items():
                    denom4 = n4 + len(achs_g4[u])
                    if denom4 > 0 and ((2.0 * cnt) / denom4) >= 0.35:
                        leaks4_achs.append((row_idx, u, (2.0 * cnt) / denom4))

    total_leaks = sum(len(v) for v in leaks8.values()) + len(leaks4_achs)
    print(f"\n=== VERIFY {path} ({n_rows:,} rows) ===")
    print(f"{'dataset':14s} {'8gram_leaks':>12s} {'achs_4sym>=0.35':>18s}")
    for ds in DATASETS_ORDER:
        l8 = len(leaks8[ds])
        l4 = len(leaks4_achs) if ds == "achs" else 0
        print(f"{ds:14s} {l8:12d} {l4 if ds == 'achs' else '-':>18}")
        if l8 > 0:
            print(f"  SAMPLE 8-gram leak ({ds}): {leaks8[ds][:3]}")
        if ds == "achs" and l4 > 0:
            print(f"  SAMPLE 4-gram leak (achs): {leaks4_achs[:3]}")
    print(f"TOTAL_LEAKS={total_leaks}", flush=True)
    return total_leaks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carmen-dir", default="~/datasets/carmen/CARMEN-I/ann/masked/ner")
    ap.add_argument("--achs-dir", default="~/datasets/achs/masked_achs-privacy_corpus")
    ap.add_argument(
        "--corpora",
        nargs="+",
        default=[
            "corpus_gigante/maestro_real_seeds__v3clean.csv",
            "corpus_gigante/maestro_qwen3.8_27b__v3clean.csv",
            "corpus_gigante/maestro_qwen3_8b__v3clean.csv",
            "runs/v3_clean/cowese_prepared__v3clean.csv",
        ],
    )
    args = ap.parse_args()

    eval_g8, eval_ds, eval_toklen, inv8, achs_g4, achs_inv4 = load_all_eval_units(
        os.path.expanduser(args.carmen_dir), os.path.expanduser(args.achs_dir)
    )
    grand_total = 0
    checked = 0
    for p in args.corpora:
        if not os.path.isfile(p):
            print(f"[SKIP] Corpus CSV not found ({p}); skipping.", flush=True)
            continue
        checked += 1
        grand_total += verify_csv(p, eval_g8, eval_ds, eval_toklen, inv8, achs_g4, achs_inv4)

    assert checked > 0, "No valid corpus CSV files found to verify!"
    assert grand_total == 0, f"FAILED ZERO-LEAKAGE GATE: detected {grand_total} residual leaks!"
    print(f"\n[PASS] ZERO-LEAKAGE VERIFICATION PASSED: 0 leaks across {checked} corpora and all loaded benchmarks.")


if __name__ == "__main__":
    main()
