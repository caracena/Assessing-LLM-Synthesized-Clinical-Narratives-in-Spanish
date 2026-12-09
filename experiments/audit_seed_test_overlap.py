#!/usr/bin/env python3
"""Experiment 1 — Seed/benchmark overlap audit (contamination check).

For every evaluation document (or sentence, for the Hugging Face NER sets) the
script finds the most similar generation seed using word 8-gram shingles and
reports the containment of the evaluation text in that seed. It also writes the
list of seeds that overlap validation/test documents, which
``decontaminate_corpus.py`` uses to clean the pretraining corpora.

CPU only. Examples
------------------
ACHS (restricted, local):
  python experiments/audit_seed_test_overlap.py \
      --seeds-dir ~/datasets/ACHS_pseudo_seeds \
      --eval-brat achs=~/datasets/achs/masked_achs-privacy_corpus \
      --split achs=configs/splits/achs__seed42.json \
      --out-dir results/overlap_achs

Public benchmarks vs the 12 ClinText-SP seed collections (needs Hugging Face access):
  python experiments/audit_seed_test_overlap.py \
      --seeds-json "corpus/por_source/*_normalizado.json" \
      --eval-hf cantemist pharmaconer livingner1 distemist meddocan caresA caresC \
      --out-dir results/overlap_public
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO_ROOT, ShingleIndex, iter_normalized_json, iter_txt_dir,  # noqa: E402
                    load_brat_dir, load_split, normalized, span_alignment_report,
                    word_tokens, write_json)

THRESHOLDS = (0.2, 0.5, 0.8, 0.9)


def sha1(text: str) -> str:
    return hashlib.sha1(normalized(text).encode("utf-8")).hexdigest()


def parse_kv(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            sys.exit(f"Expected NAME=PATH, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = os.path.expanduser(v)
    return out


def load_hf_eval(name: str):
    """Yield (part, doc_id, text) for public benchmarks using the repo loaders."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    if name in ("caresA", "caresC"):
        from datasets import load_dataset  # direct load: only the report text is needed
        for part, split_names in (("train", ["train", "validation"]), ("test", ["test"])):
            for sp in split_names:
                ds = load_dataset(f"IIC/{name}", split=sp)
                col = "text" if "text" in ds.column_names else ds.column_names[0]
                for i, t in enumerate(ds[col]):
                    yield part, f"{name}:{sp}:{i}", str(t)
    else:
        import benchmark as bm  # noqa: WPS433
        cfg = bm.DATASETS[name]
        for part, split_names in (("train", cfg["train_splits"]), ("test", [cfg["test_split"]])):
            for sp in split_names:
                hf_split = bm._hf_load(cfg["hf_name"], cfg["hf_config"], sp)
                schema = cfg["schema"] if cfg["schema"] != "auto" else bm._detect_schema(hf_split)
                loader = bm._from_token_cls if schema == "token_cls" else bm._from_bigbio_kb
                toks, _tags = loader(hf_split)
                for i, sent in enumerate(toks):
                    yield part, f"{name}:{sp}:{i}", " ".join(sent)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds-dir", nargs="*", default=[], help="Directories of seed .txt files")
    ap.add_argument("--seeds-json", nargs="*", default=[], help="Glob(s) of *_normalizado.json seed files")
    ap.add_argument("--eval-brat", nargs="*", default=[], help="NAME=DIR of BRAT evaluation corpora")
    ap.add_argument("--split", nargs="*", default=[], help="NAME=split.json assigning BRAT docs to train/val/test")
    ap.add_argument("--eval-hf", nargs="*", default=[], help="Public benchmark names (scripts/benchmark*.py registries)")
    ap.add_argument("--ngram", type=int, default=8)
    ap.add_argument("--min-tokens", type=int, default=12, help="Skip evaluation units shorter than this")
    ap.add_argument("--threshold", type=float, default=0.5, help="Containment at which a unit counts as leaked")
    ap.add_argument("--out-dir", default="results/overlap")
    args = ap.parse_args()

    # ---- seed index -------------------------------------------------------
    index = ShingleIndex(n=args.ngram)
    seed_text = {}
    for d in args.seeds_dir:
        for sid, txt, _src in iter_txt_dir(d):
            index.add(sid, txt)
            seed_text[sid] = txt
    json_paths = sorted({p for g in args.seeds_json for p in glob.glob(os.path.expanduser(g))})
    for sid, txt, _src in iter_normalized_json(json_paths):
        index.add(sid, txt)
        seed_text[sid] = txt
    if not seed_text:
        sys.exit("No seeds loaded: pass --seeds-dir and/or --seeds-json")
    print(f"Indexed {len(seed_text):,} seed documents ({len(index.inv):,} distinct {args.ngram}-grams)")

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    alignment = {}

    # ---- BRAT corpora -----------------------------------------------------
    splits = parse_kv(args.split)
    for name, d in parse_kv(args.eval_brat).items():
        docs = load_brat_dir(d)
        alignment[name] = span_alignment_report(docs)
        part_of = {}
        if name in splits:
            sp = load_split(splits[name])
            for part, files in sp.items():
                for fn in files:
                    part_of[fn] = part
        for doc in docs:
            part = part_of.get(doc["name"], "all")
            n_tok = len(word_tokens(doc["text"]))
            best, cont, exact = index.best_match(doc["text"])
            rows.append({"dataset": name, "part": part, "unit": doc["name"], "n_tokens": n_tok,
                         "best_seed": best or "", "containment": round(cont, 4), "exact": int(exact)})
        print(f"{name}: {len(docs)} documents audited")

    # ---- Hugging Face benchmarks ------------------------------------------
    for name in args.eval_hf:
        n = 0
        try:
            for part, uid, text in load_hf_eval(name):
                n_tok = len(word_tokens(text))
                if n_tok < args.min_tokens:
                    continue
                best, cont, exact = index.best_match(text)
                rows.append({"dataset": name, "part": part, "unit": uid, "n_tokens": n_tok,
                             "best_seed": best or "", "containment": round(cont, 4), "exact": int(exact)})
                n += 1
        except Exception as e:  # keep the other benchmarks if one loader fails
            print(f"[WARN] {name}: could not be audited ({type(e).__name__}: {e})")
            continue
        print(f"{name}: {n} units audited")

    # ---- outputs ------------------------------------------------------------
    det_path = os.path.join(args.out_dir, "overlap_detailed.csv")
    with open(det_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["dataset"])
        w.writeheader()
        w.writerows(rows)

    summary = defaultdict(dict)
    for r in rows:
        key = (r["dataset"], r["part"])
        s = summary[key]
        s["n"] = s.get("n", 0) + 1
        s["exact"] = s.get("exact", 0) + r["exact"]
        for t in THRESHOLDS:
            s[f">={t}"] = s.get(f">={t}", 0) + int(r["containment"] >= t)
    summary_out = []
    for (ds, part), s in sorted(summary.items()):
        rec = {"dataset": ds, "part": part, **s}
        rec["leak_rate_at_threshold"] = round(s.get(f">={args.threshold}", 0) / max(s["n"], 1), 4) \
            if f">={args.threshold}" in s else None
        summary_out.append(rec)

    # Seeds that overlap evaluation (non-train) units -> exclusion list
    excluded = defaultdict(list)
    for r in rows:
        if r["part"] in ("val", "test", "all") and r["containment"] >= args.threshold and r["best_seed"]:
            excluded[r["best_seed"]].append(f"{r['dataset']}:{r['part']}:{r['unit']}")
    excl_out = {
        "threshold": args.threshold,
        "ngram": args.ngram,
        "n_excluded_seeds": len(excluded),
        "seeds": {sid: {"sha1_normalized": sha1(seed_text[sid]), "matched_eval_units": units}
                  for sid, units in sorted(excluded.items())},
    }
    write_json(os.path.join(args.out_dir, "excluded_seeds.json"), excl_out)
    write_json(os.path.join(args.out_dir, "overlap_summary.json"),
               {"summary": summary_out, "brat_span_alignment_with_exact_read": alignment})

    print("\nContamination summary (containment of eval unit in its closest seed):")
    print(f"{'dataset':14s} {'part':6s} {'n':>6s} {'exact':>6s} " + " ".join(f"{'>=' + str(t):>7s}" for t in THRESHOLDS))
    for rec in summary_out:
        print(f"{rec['dataset']:14s} {rec['part']:6s} {rec['n']:6d} {rec['exact']:6d} "
              + " ".join(f"{rec.get('>=' + str(t), 0):7d}" for t in THRESHOLDS))
    print(f"\nSeeds overlapping val/test units at >= {args.threshold}: {len(excluded)}")
    for name, a in alignment.items():
        print(f"BRAT span alignment ({name}, CRLF-safe read): {a['misaligned']} misaligned of "
              f"{a['aligned'] + a['misaligned']} ({a['misaligned_rate']:.1%})")
    print(f"\n[OK] {det_path}\n[OK] {args.out_dir}/overlap_summary.json\n[OK] {args.out_dir}/excluded_seeds.json")


if __name__ == "__main__":
    main()
