#!/usr/bin/env python3
"""Experiment 3a — Fixed and k-fold document splits for the BRAT target corpora.

The original ``finetune_eval.py`` reshuffles CARMEN-I with every fine-tuning
seed, so seed variance and split variance are mixed and the 50-document test
set changes between seeds. This script writes split files that
``ner_eval_v2.py`` consumes:

* ``fixed``  one 80/10/10 split, identical for every model and seed.
* ``kfold``  K folds; fold k uses part k as test, a random 10% of the
             remaining documents as validation and the rest as training, so
             every document is tested exactly once (K=5: 70/10/20).

Both modes stratify by a document-type pattern taken from the file name
(``--group-regex``) and can keep documents that overlap the generation seeds
out of validation/test (``--overlap-csv``), which yields a contamination-free
evaluation without re-pretraining.

Examples
--------
  python experiments/make_splits.py kfold --brat-dir ~/datasets/carmen/CARMEN-I/ann/masked/ner \
      --k 5 --group-regex "CARMEN-I_([A-Z]+)_" --out configs/splits/carmen_i__5fold.json

  python experiments/make_splits.py kfold --brat-dir ~/datasets/achs/masked_achs-privacy_corpus \
      --k 5 --group-regex "^(\\d)_" --out configs/splits/achs__5fold.json

  # ACHS split whose val/test exclude documents found in the seed pool
  python experiments/make_splits.py fixed --brat-dir ~/datasets/achs/masked_achs-privacy_corpus \
      --group-regex "^(\\d)_" --overlap-csv results/overlap_achs/overlap_detailed.csv \
      --overlap-threshold 0.5 --out configs/splits/achs__clean_seed42.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_json  # noqa: E402


def list_docs(brat_dir: str):
    d = Path(brat_dir).expanduser()
    return sorted(p.name for p in d.glob("*.txt") if (d / (p.stem + ".ann")).exists())


def group_of(name: str, pattern: str | None) -> str:
    if not pattern:
        return "all"
    m = re.search(pattern, name)
    return m.group(1) if m else "other"


def leaked_docs(csv_path: str | None, threshold: float) -> set:
    if not csv_path:
        return set()
    out = set()
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if float(r["containment"]) >= threshold:
                out.add(r["unit"])
    return out


def stratified_parts(names, k, pattern, rng):
    """Deal documents of each group round-robin into k parts."""
    by_group = defaultdict(list)
    for n in names:
        by_group[group_of(n, pattern)].append(n)
    parts = [[] for _ in range(k)]
    offset = 0
    for g in sorted(by_group):
        docs = by_group[g][:]
        rng.shuffle(docs)
        for i, n in enumerate(docs):
            parts[(i + offset) % k].append(n)
        offset += len(docs)
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fixed", "kfold"])
    ap.add_argument("--brat-dir", required=True)
    ap.add_argument("--k", type=int, default=5, help="Number of folds (kfold mode)")
    ap.add_argument("--val-share", type=float, default=0.10,
                    help="kfold: share of all documents held out from the non-test parts for model selection")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-regex", default=None, help="Regex with one group giving the stratum from the file name")
    ap.add_argument("--overlap-csv", default=None, help="overlap_detailed.csv from audit_seed_test_overlap.py")
    ap.add_argument("--overlap-threshold", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    names = list_docs(args.brat_dir)
    leaked = leaked_docs(args.overlap_csv, args.overlap_threshold)
    eligible = [n for n in names if n not in leaked]
    forced_train = [n for n in names if n in leaked]
    if not names:
        sys.exit(f"No BRAT documents found in {args.brat_dir}")

    meta = {"brat_dir": args.brat_dir, "seed": args.seed, "group_regex": args.group_regex,
            "n_docs": len(names), "n_forced_to_train_due_to_seed_overlap": len(forced_train),
            "overlap_threshold": args.overlap_threshold if args.overlap_csv else None}

    if args.mode == "fixed":
        parts = stratified_parts(eligible, 10, args.group_regex, rng)
        test, val = parts[0], parts[1]
        # keep the split at 80/10/10 of the full corpus when documents were forced to train
        target_eval = round(0.1 * len(names))
        pool = [n for p in parts[2:] for n in p]
        while len(test) < target_eval and pool:
            test.append(pool.pop())
        while len(val) < target_eval and pool:
            val.append(pool.pop())
        train = pool + forced_train
        out = {"meta": meta, "train": sorted(train), "val": sorted(val), "test": sorted(test)}
        summary = {k: len(out[k]) for k in ("train", "val", "test")}
    else:
        parts = stratified_parts(eligible, args.k, args.group_regex, rng)
        folds = []
        for i in range(args.k):
            test = parts[i]
            rest = [n for j, p in enumerate(parts) if j != i for n in p]
            random.Random(args.seed + i).shuffle(rest)
            n_val = max(1, round(args.val_share * len(names)))
            val, train = rest[:n_val], rest[n_val:] + forced_train
            folds.append({"train": sorted(train), "val": sorted(val), "test": sorted(test)})
        out = {"meta": meta, "folds": folds}
        summary = [{k: len(f[k]) for k in ("train", "val", "test")} for f in folds]

    write_json(args.out, out)
    groups = Counter(group_of(n, args.group_regex) for n in names)
    print(f"[OK] {args.mode} split written to {args.out}")
    print(f"  documents: {len(names)} | strata: {dict(groups)} | forced to train (seed overlap): {len(forced_train)}")
    print(f"  sizes: {json.dumps(summary)}")
    if forced_train:
        test_groups = Counter(group_of(n, args.group_regex) for n in (out.get("test") or out["folds"][0]["test"]))
        print(f"  test strata after exclusion: {dict(test_groups)} (check for distribution shift)")


if __name__ == "__main__":
    main()
