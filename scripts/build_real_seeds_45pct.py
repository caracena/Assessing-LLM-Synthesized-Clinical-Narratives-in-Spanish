#!/usr/bin/env python3
"""Build proportion-matched (44.625% clinical share) + compute-matched Real Seeds control.

Prevents internal MLM train/val leakage by splitting unique documents FIRST (95/5, seed=42),
asserting 0 normalized SHA-1 overlap between train and val, and upsampling strictly within
each split to match Flagship 27B's exact 44.625% clinical share (202,683 / 454,193).

Counts exact 512/128 sliding windows and tokens with FacebookAI/xlm-roberta-large
tokenizer to compute the exact --epochs needed to match 66,378 scheduled optimizer steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import unicodedata

import pandas as pd


TARGET_CLINICAL_SHARE = 202683 / 454193  # Exact Flagship 27B v3 clinical share (~44.625%)
TARGET_STEPS = 66378.0
TARGET_TRAIN_TOKENS_TOTAL = 221334996 * 0.95 * 3.0  # Flagship 27B v3 (3.0 epochs over 95% train split)


def normalize_for_hash(text: str) -> str:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    t = re.sub(r"\s+", " ", t.strip().lower())
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def load_texts(csv_path: str) -> list[str]:
    df = pd.read_csv(csv_path, usecols=["text"])
    texts = [t.strip() for t in df["text"].dropna().astype(str).tolist() if t.strip()]
    return texts


def upsample_to_target(texts: list[str], target_count: int, rng: random.Random) -> list[str]:
    n = len(texts)
    assert n > 0 and target_count >= n, f"Invalid upsample: n={n}, target={target_count}"
    full_copies, remainder = divmod(target_count, n)
    out = texts * full_copies
    if remainder > 0:
        out.extend(rng.sample(texts, remainder))
    assert len(out) == target_count
    return out


def count_windows(csv_path: str, tokenizer, max_length: int = 512, stride: int = 128, batch: int = 2000):
    n_docs = n_win = n_tok = 0
    for chunk in pd.read_csv(csv_path, usecols=["text"], chunksize=batch):
        texts = [t for t in chunk["text"].dropna().astype(str).tolist() if t.strip()]
        if not texts:
            continue
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            padding=False,
        )
        n_docs += len(texts)
        n_win += len(enc["input_ids"])
        n_tok += sum(len(x) for x in enc["input_ids"])
    return n_docs, n_win, n_tok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real-csv", default="corpus_gigante/maestro_real_seeds__v3clean.csv")
    ap.add_argument("--cowese-csv", default="runs/v3_clean/cowese_prepared__v3clean.csv")
    ap.add_argument("--train-out", default="runs/v3_clean/real_45pct_train.csv")
    ap.add_argument("--val-out", default="runs/v3_clean/real_45pct_val.csv")
    ap.add_argument("--report-out", default="results/v3_audit/compute_matching_real_45pct.json")
    ap.add_argument("--tokenizer", default="FacebookAI/xlm-roberta-large")
    ap.add_argument("--val-split", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    real_texts = load_texts(args.real_csv)
    cowese_texts = load_texts(args.cowese_csv)
    print(f"Loaded real={len(real_texts):,} ({args.real_csv}), cowese={len(cowese_texts):,} ({args.cowese_csv})")

    # Split unique documents FIRST (95/5, deterministic seed)
    real_shuf = list(real_texts)
    cowese_shuf = list(cowese_texts)
    rng.shuffle(real_shuf)
    rng.shuffle(cowese_shuf)

    real_val_n = int(round(len(real_shuf) * args.val_split))
    cowese_val_n = int(round(len(cowese_shuf) * args.val_split))

    real_val = real_shuf[:real_val_n]
    real_train = real_shuf[real_val_n:]
    cowese_val = cowese_shuf[:cowese_val_n]
    cowese_train = cowese_shuf[cowese_val_n:]

    # Assert 0 normalized hash overlap between train and val (prevents upsampling leakage)
    train_hashes = {normalize_for_hash(t) for t in real_train} | {normalize_for_hash(t) for t in cowese_train}
    val_hashes = {normalize_for_hash(t) for t in real_val} | {normalize_for_hash(t) for t in cowese_val}
    overlap = train_hashes & val_hashes
    assert len(overlap) == 0, f"Train/val normalized hash leakage detected: {len(overlap)} colliding docs!"
    print(
        f"Split verified 0 hash overlap: real_train={len(real_train):,}, real_val={len(real_val):,}, "
        f"cowese_train={len(cowese_train):,}, cowese_val={len(cowese_val):,}"
    )

    # Upsample strictly within each split to match Flagship 27B clinical share (202,683 / 454,193)
    target_train_clin = int(round(len(cowese_train) * TARGET_CLINICAL_SHARE / (1.0 - TARGET_CLINICAL_SHARE)))
    target_val_clin = int(round(len(cowese_val) * TARGET_CLINICAL_SHARE / (1.0 - TARGET_CLINICAL_SHARE)))

    train_clin_up = upsample_to_target(real_train, target_train_clin, rng)
    val_clin_up = upsample_to_target(real_val, target_val_clin, rng)

    train_all = train_clin_up + cowese_train
    val_all = val_clin_up + cowese_val
    rng.shuffle(train_all)
    rng.shuffle(val_all)

    os.makedirs(os.path.dirname(os.path.abspath(args.train_out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.val_out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)

    pd.DataFrame({"text": train_all}).to_csv(args.train_out, index=False)
    pd.DataFrame({"text": val_all}).to_csv(args.val_out, index=False)

    train_share = len(train_clin_up) / len(train_all)
    val_share = len(val_clin_up) / len(val_all)
    print(
        f"Wrote train={len(train_all):,} ({train_share*100:.3f}% clinical) -> {args.train_out}\n"
        f"Wrote val={len(val_all):,} ({val_share*100:.3f}% clinical) -> {args.val_out}"
    )

    # Count exact sliding windows & tokens with XLM-R tokenizer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tr_d, tr_w, tr_t = count_windows(args.train_out, tok, args.max_length, args.stride)
    va_d, va_w, va_t = count_windows(args.val_out, tok, args.max_length, args.stride)

    steps_per_epoch = math.ceil(tr_w / args.batch_size)
    epochs_for_target = round(TARGET_STEPS / steps_per_epoch, 4)
    eff_real_seed_epochs = round((len(train_clin_up) / len(real_train)) * epochs_for_target, 2)
    eff_cowese_epochs = round(epochs_for_target, 3)
    tok_ratio = round((tr_t * epochs_for_target) / TARGET_TRAIN_TOKENS_TOTAL, 3)

    report = {
        "target_clinical_share": round(TARGET_CLINICAL_SHARE, 6),
        "target_total_steps": TARGET_STEPS,
        "seed": args.seed,
        "unique_split_counts": {
            "real_train_unique": len(real_train),
            "real_val_unique": len(real_val),
            "cowese_train_unique": len(cowese_train),
            "cowese_val_unique": len(cowese_val),
            "train_val_hash_overlap": 0,
        },
        "upsampled_counts": {
            "train_clinical_rows": len(train_clin_up),
            "train_cowese_rows": len(cowese_train),
            "train_total_docs": tr_d,
            "train_clinical_share": round(train_share, 6),
            "val_clinical_rows": len(val_clin_up),
            "val_cowese_rows": len(cowese_val),
            "val_total_docs": va_d,
            "val_clinical_share": round(val_share, 6),
        },
        "windows_and_tokens": {
            "train_windows": tr_w,
            "train_tokens": tr_t,
            "val_windows": va_w,
            "val_tokens": va_t,
        },
        "steps_per_epoch": steps_per_epoch,
        "epochs_for_66378_steps": epochs_for_target,
        "effective_real_seed_epochs": eff_real_seed_epochs,
        "effective_cowese_epochs": eff_cowese_epochs,
        "token_exposure_ratio_vs_27b": tok_ratio,
        "files": {
            "train_csv": args.train_out,
            "val_csv": args.val_out,
        },
    }
    with open(args.report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"EPOCHS={epochs_for_target}")
    print(f"[OK] {args.report_out}")


if __name__ == "__main__":
    main()
