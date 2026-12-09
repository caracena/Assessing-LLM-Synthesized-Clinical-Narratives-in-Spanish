#!/usr/bin/env python3
"""Experiment 5 — Copying/novelty audit v2 for the synthetic corpora.

The published audit (``scripts/analyze_privacy_memorization.py``) compares each
output only with its own seed. The generator prompt also contains two RAG
exemplars (other seeds of the same source), so an output can copy text that the
published audit never looks for. This script measures, for a random sample of
outputs per source and generator:

* k-gram containment (k=10 by default) in the own seed, in the RAG exemplars
  and in the closest *other* seed of the whole pool;
* longest common token substring with the own seed and with the closest seed;
* aligned 3-gram novelty (share of output 3-grams absent from its own seed;
  replaces the unaligned corpus-level novelty in analyze_corpus_diversity.py);
* clinical concepts and novel concepts per 100 tokens (length-normalised,
  using the lexicon of scripts/analyze_clinical_novelty.py);
* case-insensitive proper-name carry-over (the published audit only matched
  capitalised names, but ACHS seeds were lower-cased before generation).

Example
-------
  python experiments/audit_synthetic_overlap_v2.py \
      --synthetic 8B=corpus/sinteticos 27B=corpus/sinteticos_qwen3.8_27b \
      --sources achs_pseudo cantemist cares spaccc \
      --seeds-json "corpus/por_source/*_normalizado.json" \
      --max-docs 3000 --out-dir results/v2/overlap_synthetic
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, ShingleIndex, iter_normalized_json, iter_txt_dir, normalized, word_tokens  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))


def kgrams(toks, k):
    return {tuple(toks[i:i + k]) for i in range(len(toks) - k + 1)} if len(toks) >= k else set()


def containment(out_toks, ref_toks, k):
    o = kgrams(out_toks, k)
    return len(o & kgrams(ref_toks, k)) / len(o) if o else 0.0


def lcs_tokens(a, b):
    """Length of the longest common contiguous token span."""
    if not a or not b:
        return 0
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size


def sha1(text):
    return hashlib.sha1(normalized(text).encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", nargs="+", required=True, help="GEN=DIR with sintetico_<source>.json files")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--seeds-json", nargs="*", default=[])
    ap.add_argument("--seeds-dir", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-docs", type=int, default=3000, help="Outputs sampled per generator and source")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results/v2/overlap_synthetic")
    args = ap.parse_args()

    try:
        from analyze_clinical_novelty import extract_clinical_concepts
    except Exception as e:  # pragma: no cover
        print(f"[WARN] concept extractor unavailable ({e}); concept columns will be empty")
        extract_clinical_concepts = None
    try:
        from audit_pii_leakage import COMMON_NAMES
        names = {n.lower() for n in COMMON_NAMES}
    except Exception:
        names = set()

    # ---- seed pool --------------------------------------------------------------
    pool = ShingleIndex(n=args.k)
    id_by_sha = {}
    paths = sorted({p for g in args.seeds_json for p in glob.glob(os.path.expanduser(g))})
    seed_iter = list(iter_normalized_json(paths))
    for d in args.seeds_dir:
        seed_iter.extend(iter_txt_dir(d))
    seed_tokens = {}
    for sid, txt, _src in seed_iter:
        pool.add(sid, txt)
        id_by_sha[sha1(txt)] = sid
        seed_tokens[sid] = word_tokens(txt)
    print(f"Seed pool: {len(seed_tokens):,} documents")

    rng = random.Random(args.seed)
    rows = []
    for spec in args.synthetic:
        gen, d = spec.split("=", 1)
        for src in args.sources:
            jf = Path(d) / f"sintetico_{src}.json"
            if not jf.exists():
                print(f"[SKIP] {jf} not found")
                continue
            data = json.loads(jf.read_text(encoding="utf-8"))
            items = [(doc, t) for doc in data.get("documents", []) for t in doc.get("generated_texts", []) if t]
            sample = rng.sample(items, min(args.max_docs, len(items)))
            for doc, text in sample:
                o = word_tokens(text)
                s = word_tokens(doc.get("source_text", ""))
                own_id = id_by_sha.get(sha1(doc.get("source_text", "")))
                rag = [word_tokens(t) for t in doc.get("retrieved", []) or []][:2]  # prompt uses the first two
                # closest other seed in the pool
                sh = {" ".join(o[i:i + args.k]) for i in range(len(o) - args.k + 1)}
                cnt = Counter()
                for g in sh:
                    for sid in pool.inv.get(g, ()):
                        if sid != own_id:
                            cnt[sid] += 1
                near_id, near_c = (cnt.most_common(1)[0] if cnt else (None, 0))
                near_tok = seed_tokens.get(near_id, [])
                rec = {
                    "generator": gen, "source": src, "n_tokens": len(o),
                    f"c{args.k}_own": containment(o, s, args.k),
                    f"c{args.k}_rag_max": max([containment(o, r, args.k) for r in rag], default=0.0),
                    f"c{args.k}_pool_other": near_c / len(sh) if sh else 0.0,
                    "lcs_own": lcs_tokens(o, s),
                    "lcs_pool_other": lcs_tokens(o, near_tok) if near_id else 0,
                    "novel3_vs_own": 1 - containment(o, s, 3),
                    "names_carried": len({w for w in set(s) & set(o) if w in names}) if names else None,
                }
                if extract_clinical_concepts:
                    co, cs = extract_clinical_concepts(text), extract_clinical_concepts(doc.get("source_text", ""))
                    rec["concepts_per_100tok"] = 100 * len(co) / max(len(o), 1)
                    rec["novel_concepts_per_100tok"] = 100 * len(co - cs) / max(len(o), 1)
                rows.append(rec)
            print(f"  {gen} / {src}: {len(sample)} outputs audited")

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "synthetic_overlap_detailed.csv"), index=False)
    k = args.k
    agg = df.groupby(["generator", "source"]).agg(
        n=("n_tokens", "size"), mean_tokens=("n_tokens", "mean"),
        **{f"c{k}_own": (f"c{k}_own", "mean"), f"c{k}_rag_max": (f"c{k}_rag_max", "mean"),
           f"c{k}_pool_other": (f"c{k}_pool_other", "mean")},
        lcs_own_mean=("lcs_own", "mean"), lcs_pool_other_mean=("lcs_pool_other", "mean"),
        share_lcs_own_ge10=("lcs_own", lambda x: (x >= 10).mean()),
        share_lcs_pool_ge10=("lcs_pool_other", lambda x: (x >= 10).mean()),
        novel3_vs_own=("novel3_vs_own", "mean"),
        **({"concepts_per_100tok": ("concepts_per_100tok", "mean"),
            "novel_concepts_per_100tok": ("novel_concepts_per_100tok", "mean")} if "concepts_per_100tok" in df else {}),
        **({"share_with_name_carryover": ("names_carried", lambda x: (x > 0).mean())} if names else {}),
    ).reset_index()
    agg.to_csv(os.path.join(args.out_dir, "synthetic_overlap_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print(agg.round(4).to_string(index=False))
    print(f"\n[OK] {args.out_dir}/synthetic_overlap_summary.csv")


if __name__ == "__main__":
    main()
