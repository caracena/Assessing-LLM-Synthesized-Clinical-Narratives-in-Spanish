#!/usr/bin/env python3
"""Experiment 3b — Corrected NER fine-tuning/evaluation for BRAT corpora (CARMEN-I, ACHS).

Fixes three problems found in ``scripts/finetune_eval.py``:

1. **CRLF offsets.** Text is read with ``newline=''`` so BRAT character offsets
   stay aligned. With the default ``open()`` 86% of ACHS entities were shifted.
   The script aborts if more than ``--max-misaligned`` of the spans do not
   match their surface string.
2. **Truncation.** Documents are encoded with a sliding window
   (``--max-length`` / ``--stride``) for training *and* prediction; nothing is
   dropped. With truncation at 512 subwords about a quarter of CARMEN-I
   entities were silently left out of training and evaluation.
3. **Tokenizer-dependent scoring.** Labels live on words (regex
   ``\\w+|[^\\w\\s]``), predictions are read from each word's first subword
   (averaged over overlapping windows), and entity-level F1 is computed per
   document on word sequences. Every model is therefore scored against the same
   gold entities, whatever its tokenizer.

It also uses fixed or k-fold splits (``make_splits.py``) instead of a
seed-dependent shuffle, and writes per-document TP/FP/FN counts so that
``stats_v2.py`` can compute paired bootstrap confidence intervals.

Example
-------
  python experiments/ner_eval_v2.py \
      --base-model runs/clinical-synth-27b-n10/final \
      --brat-dir ~/datasets/carmen/CARMEN-I/ann/masked/ner --dataset-name carmen_i \
      --fold-file configs/splits/carmen_i__5fold.json --fold 0 --seed 42 \
      --results-csv results/v2/results_target_ner_v2.csv --perdoc-dir results/v2/perdoc
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_brat_dir, load_fold, load_split, span_alignment_report  # noqa: E402

WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


# --------------------------------------------------------------------------
# Word segmentation and gold labels (tokenizer independent)
# --------------------------------------------------------------------------

def words_with_offsets(text: str):
    return [(m.group(0), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def gold_word_labels(words, spans):
    """BIO labels on words. Overlapping/nested spans: the earlier (longer) span
    wins; the number of dropped spans is returned for reporting."""
    labels = ["O"] * len(words)
    dropped = 0
    starts = np.array([w[1] for w in words]) if words else np.array([], dtype=int)
    ends = np.array([w[2] for w in words]) if words else np.array([], dtype=int)
    for s, e, typ, _surf in spans:
        idx = np.where((starts < e) & (ends > s))[0]
        if len(idx) == 0 or any(labels[i] != "O" for i in idx):
            dropped += 1
            continue
        labels[idx[0]] = "B-" + typ
        for i in idx[1:]:
            labels[i] = "I-" + typ
    return labels, dropped


def entities(seq):
    """Set of (type, start, end) chunks; conlleval-style (I- after O starts a chunk)."""
    out, cur = [], None
    for i, lab in enumerate(list(seq) + ["O"]):
        if lab == "O" or lab.startswith("B-") or (lab.startswith("I-") and (cur is None or cur[0] != lab[2:])):
            if cur is not None:
                out.append((cur[0], cur[1], i - 1))
                cur = None
            if lab != "O":
                cur = (lab[2:], i)
    return set(out)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# --------------------------------------------------------------------------
# Windowed encoding
# --------------------------------------------------------------------------

def encode_doc_windows(word_strs, word_labels, tokenizer, label2id, max_length, stride):
    enc = tokenizer(
        word_strs,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
    )
    feats = []
    for w in range(len(enc["input_ids"])):
        wids = enc.word_ids(w)
        labs, prev = [], None
        for wid in wids:
            if wid is None or wid == prev:
                labs.append(-100)
            else:
                labs.append(label2id[word_labels[wid]] if word_labels is not None else 0)
            prev = wid
        feats.append({
            "input_ids": enc["input_ids"][w],
            "attention_mask": enc["attention_mask"][w],
            "labels": labs,
            "_word_ids": wids,
        })
    return feats


def build_features(docs, tokenizer, label2id, max_length, stride):
    feats, owners = [], []
    for di, d in enumerate(docs):
        for f in encode_doc_windows([w[0] for w in d["words"]], d["labels"], tokenizer, label2id, max_length, stride):
            feats.append(f)
            owners.append(di)
    return feats, owners


class FeatDataset:
    def __init__(self, feats):
        self.feats = feats

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        f = self.feats[i]
        return {"input_ids": f["input_ids"], "attention_mask": f["attention_mask"], "labels": f["labels"]}


def aggregate_word_predictions(logits, feats, owners, docs, n_labels):
    """Average first-subword probabilities over windows -> one label per word."""
    probs_sum = [np.zeros((len(d["words"]), n_labels), dtype=np.float64) for d in docs]
    counts = [np.zeros(len(d["words"]), dtype=np.int32) for d in docs]
    for i, (f, di) in enumerate(zip(feats, owners)):
        lg = logits[i]
        prev = None
        for j, wid in enumerate(f["_word_ids"]):
            if wid is not None and wid != prev and j < lg.shape[0]:
                x = lg[j] - lg[j].max()
                p = np.exp(x) / np.exp(x).sum()
                probs_sum[di][wid] += p
                counts[di][wid] += 1
            prev = wid
    preds = []
    for ps, c in zip(probs_sum, counts):
        lab = np.argmax(ps, axis=1)
        lab[c == 0] = 0  # unseen word -> "O" (should not happen with windows)
        preds.append(lab)
    return preds, int(sum(int((c == 0).sum()) for c in counts))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", required=True)
    p.add_argument("--brat-dir", required=True)
    p.add_argument("--dataset-name", required=True, help="Label written to the results CSV (e.g. carmen_i, achs)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--split-file", help="JSON with train/val/test file names")
    g.add_argument("--fold-file", help="JSON with {'folds': [...]} from make_splits.py kfold")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=float, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.0)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--max-misaligned", type=float, default=0.02,
                   help="Abort if more than this share of BRAT spans do not match their text")
    p.add_argument("--output-dir", default="./checkpoints_v2")
    p.add_argument("--keep-checkpoint", action="store_true")
    p.add_argument("--results-csv", default="results/v2/results_target_ner_v2.csv")
    p.add_argument("--perdoc-dir", default="results/v2/perdoc")
    p.add_argument("--save-predictions", action="store_true", help="Write predicted character spans per test doc")
    p.add_argument("--use-cpu", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    docs = load_brat_dir(args.brat_dir)
    if not docs:
        sys.exit(f"No BRAT documents in {args.brat_dir}")
    align = span_alignment_report(docs)
    print(f"Loaded {len(docs)} documents; span alignment: {align['misaligned']} misaligned "
          f"({align['misaligned_rate']:.2%})")
    if align["misaligned_rate"] > args.max_misaligned:
        sys.exit("Too many misaligned spans: check encodings/line endings before training.")

    dropped_total = 0
    for d in docs:
        d["words"] = words_with_offsets(d["text"])
        d["labels"], dropped = gold_word_labels(d["words"], d["spans"])
        dropped_total += dropped
    types = sorted({s[2] for d in docs for s in d["spans"]})
    label_list = ["O"] + [f"{b}-{t}" for t in types for b in ("B", "I")]
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for l, i in label2id.items()}
    print(f"Entity types: {types} | spans dropped as nested/overlapping: {dropped_total}")

    split = load_fold(args.fold_file, args.fold) if args.fold_file else load_split(args.split_file)
    by_name = {d["name"]: d for d in docs}
    missing = [n for part in split.values() for n in part if n not in by_name]
    if missing:
        print(f"[WARN] {len(missing)} split entries not found in {args.brat_dir} (e.g. {missing[:3]})")
    train_docs = [by_name[n] for n in split["train"] if n in by_name]
    val_docs = [by_name[n] for n in split["val"] if n in by_name]
    test_docs = [by_name[n] for n in split["test"] if n in by_name]
    rng = random.Random(args.seed)
    rng.shuffle(train_docs)
    if args.train_fraction < 1.0:
        train_docs = train_docs[: max(1, int(len(train_docs) * args.train_fraction))]
    print(f"Split: {len(train_docs)} train / {len(val_docs)} val / {len(test_docs)} test")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    # Byte-level BPE tokenizers (RoBERTa-style) need add_prefix_space for pre-split words.
    if getattr(tokenizer, "add_prefix_space", None) is False:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, add_prefix_space=True)
    if not getattr(tokenizer, "is_fast", False):
        sys.exit("A fast tokenizer is required (word_ids/overflow mapping).")

    tr_feats, _ = build_features(train_docs, tokenizer, label2id, args.max_length, args.stride)
    va_feats, va_own = build_features(val_docs, tokenizer, label2id, args.max_length, args.stride)
    te_feats, te_own = build_features(test_docs, tokenizer, label2id, args.max_length, args.stride)
    print(f"Windows: {len(tr_feats)} train / {len(va_feats)} val / {len(te_feats)} test "
          f"(max_length={args.max_length}, stride={args.stride})")

    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, num_labels=len(label_list), id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True)

    def doc_level_f1(logits, feats, owners, dset):
        preds, _ = aggregate_word_predictions(logits, feats, owners, dset, len(label_list))
        tp = fp = fn = 0
        for d, pr in zip(dset, preds):
            g = entities(d["labels"])
            p = entities([id2label[int(x)] for x in pr])
            tp += len(g & p)
            fp += len(p - g)
            fn += len(g - p)
        return prf(tp, fp, fn)[2]

    def compute_metrics(eval_pred):
        logits = eval_pred.predictions if hasattr(eval_pred, "predictions") else eval_pred[0]
        return {"f1": doc_level_f1(logits, va_feats, va_own, val_docs)}

    cuda = torch.cuda.is_available() and not args.use_cpu
    bf16 = cuda and torch.cuda.is_bf16_supported()
    tag = (f"{args.dataset_name}__{args.base_model.strip('/').replace('/', '__')}"
           f"__{Path(args.fold_file or args.split_file).stem}__f{args.fold}__s{args.seed}"
           f"__tf{int(args.train_fraction * 100)}")
    ckpt = os.path.join(args.output_dir, tag)
    steps_total = int(np.ceil(len(tr_feats) / args.batch_size) * args.epochs)
    warmup_steps = int(args.warmup_ratio * steps_total)  # warmup_ratio was removed in transformers 5
    targs = TrainingArguments(
        output_dir=ckpt, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay, warmup_steps=warmup_steps,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        seed=args.seed, bf16=bf16, fp16=cuda and not bf16, use_cpu=args.use_cpu,
        logging_steps=50, report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=FeatDataset(tr_feats),
                      eval_dataset=FeatDataset(va_feats), compute_metrics=compute_metrics,
                      data_collator=DataCollatorForTokenClassification(tokenizer))
    trainer.train()

    out = trainer.predict(FeatDataset(te_feats))
    preds, unseen = aggregate_word_predictions(out.predictions, te_feats, te_own, test_docs, len(label_list))

    Path(args.perdoc_dir).mkdir(parents=True, exist_ok=True)
    perdoc_path = os.path.join(args.perdoc_dir, tag + ".jsonl")
    TP = FP = FN = 0
    by_type = {t: [0, 0, 0] for t in types}
    pred_records = []
    with open(perdoc_path, "w", encoding="utf-8") as fo:
        for d, pr in zip(test_docs, preds):
            g = entities(d["labels"])
            p = entities([id2label[int(x)] for x in pr])
            tp, fp, fn = len(g & p), len(p - g), len(g - p)
            TP, FP, FN = TP + tp, FP + fp, FN + fn
            rec_t = {}
            for t in types:
                gt = {e for e in g if e[0] == t}
                pt = {e for e in p if e[0] == t}
                c = [len(gt & pt), len(pt - gt), len(gt - pt)]
                rec_t[t] = c
                by_type[t] = [a + b for a, b in zip(by_type[t], c)]
            fo.write(json.dumps({"doc": d["name"], "tp": tp, "fp": fp, "fn": fn, "by_type": rec_t}) + "\n")
            if args.save_predictions:
                pred_records.append({"doc": d["name"], "pred": [
                    {"type": t, "start": d["words"][s][1], "end": d["words"][e][2],
                     "text": d["text"][d["words"][s][1]:d["words"][e][2]]} for t, s, e in sorted(p, key=lambda x: x[1])]})
    if args.save_predictions:
        with open(os.path.join(args.perdoc_dir, tag + ".pred.json"), "w", encoding="utf-8") as f:
            json.dump(pred_records, f, ensure_ascii=False, indent=1)

    P, R, F = prf(TP, FP, FN)
    print(f"\n{'=' * 64}\nRESULT {args.base_model} | {args.dataset_name} | fold {args.fold} | seed {args.seed}")
    print(f"  P={P:.4f} R={R:.4f} F1={F:.4f}  (TP={TP} FP={FP} FN={FN}; words without prediction: {unseen})")
    for t, (tp, fp, fn) in by_type.items():
        print(f"    {t:16s} F1={prf(tp, fp, fn)[2]:.4f}  (gold={tp + fn})")
    print("=" * 64)

    Path(args.results_csv).parent.mkdir(parents=True, exist_ok=True)
    new = not os.path.exists(args.results_csv)
    fields = ["timestamp", "model", "dataset", "precision", "recall", "f1", "epochs", "seed",
              "train_fraction", "n_train", "n_val", "n_test", "split_file", "fold", "eval_version",
              "n_gold_entities", "spans_dropped_nested", "max_length", "stride", "perdoc_file"]
    with open(args.results_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "model": args.base_model,
            "dataset": args.dataset_name, "precision": f"{P:.4f}", "recall": f"{R:.4f}", "f1": f"{F:.4f}",
            "epochs": args.epochs, "seed": args.seed, "train_fraction": f"{args.train_fraction:.2f}",
            "n_train": len(train_docs), "n_val": len(val_docs), "n_test": len(test_docs),
            "split_file": args.fold_file or args.split_file, "fold": args.fold, "eval_version": "v2-word-window",
            "n_gold_entities": TP + FN, "spans_dropped_nested": dropped_total,
            "max_length": args.max_length, "stride": args.stride, "perdoc_file": perdoc_path,
        })
    if not args.keep_checkpoint:
        shutil.rmtree(ckpt, ignore_errors=True)


if __name__ == "__main__":
    main()
