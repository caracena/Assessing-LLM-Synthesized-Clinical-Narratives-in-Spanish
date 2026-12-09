#!/usr/bin/env python3
"""Experiment 4 — Compute-matched Real Seeds control.

Counts the 512-token training windows each corpus produces with exactly the
chunking of ``scripts/pretraining_mlm.py`` (sliding window, stride 128, 5%
held out for validation) and prints the number of epochs the control corpus
needs so that it receives the same number of optimizer steps as the target
(Flagship) run. Re-running the control with that ``--epochs`` value repeats the
authentic seeds instead of giving them half the updates.

Example
-------
  python experiments/match_compute.py \
      --target-corpus corpus_gigante/corpus_train_27b_n10_cowese.csv \
      --control-corpus corpus_gigante/corpus_train_real_seeds.csv \
      --target-epochs 3 --batch-size 32 --world-size 1
  # then: python scripts/pretraining_mlm.py --corpus corpus_gigante/corpus_train_real_seeds.csv \
  #        --output_dir runs/real-seeds-cowese-matched --epochs <printed value> ...
"""

from __future__ import annotations

import argparse
import json
import math

import pandas as pd


def count_windows(csv_path, tokenizer, max_length, stride, batch=2000):
    n_docs = n_win = n_tok = 0
    for chunk in pd.read_csv(csv_path, usecols=["text"], chunksize=batch):
        texts = [t for t in chunk["text"].dropna().astype(str).tolist() if t.strip()]
        if not texts:
            continue
        enc = tokenizer(texts, truncation=True, max_length=max_length, stride=stride,
                        return_overflowing_tokens=True, padding=False)
        n_docs += len(texts)
        n_win += len(enc["input_ids"])
        n_tok += sum(len(x) for x in enc["input_ids"])
    return n_docs, n_win, n_tok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-corpus", required=True)
    ap.add_argument("--control-corpus", required=True)
    ap.add_argument("--tokenizer", default="FacebookAI/xlm-roberta-large")
    ap.add_argument("--target-epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=32, help="Per-device batch size used in pretraining_mlm.py")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--world-size", type=int, default=1, help="Number of GPUs (DDP) used in the target run")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--val-split", type=float, default=0.05)
    ap.add_argument("--out", default="results/compute_matching.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eff_bs = args.batch_size * args.grad_accum * args.world_size

    report = {}
    for role, path in (("target", args.target_corpus), ("control", args.control_corpus)):
        d, w, t = count_windows(path, tok, args.max_length, args.stride)
        train_w = int(round(w * (1 - args.val_split)))
        report[role] = {"corpus": path, "docs": d, "windows": w, "train_windows": train_w, "tokens": t,
                        "steps_per_epoch": math.ceil(train_w / eff_bs)}
        print(f"{role:8s} {path}: {d:,} docs -> {w:,} windows ({t:,} tokens), "
              f"{report[role]['steps_per_epoch']:,} steps/epoch at effective batch {eff_bs}")

    target_steps = report["target"]["steps_per_epoch"] * args.target_epochs
    control_epochs = target_steps / report["control"]["steps_per_epoch"]
    report["target_total_steps"] = target_steps
    report["control_epochs_for_equal_steps"] = round(control_epochs, 3)
    report["control_tokens_seen_ratio"] = round(
        (report["control"]["tokens"] * control_epochs) / (report["target"]["tokens"] * args.target_epochs), 3)
    print(f"\nTarget total optimizer steps: {target_steps:,.0f}")
    print(f"Control needs --epochs {control_epochs:.3f} to match them "
          f"(tokens seen ratio control/target = {report['control_tokens_seen_ratio']}).")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] {args.out}")


if __name__ == "__main__":
    main()
