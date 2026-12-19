#!/usr/bin/env python3
"""Experiment 3c — Statistics for the corrected evaluation (ner_eval_v2.py outputs).

For each dataset and training fraction it reports, per model, the mean and SD
of F1 over evaluation units (seed x fold) and, for every contrast
target-vs-baseline:

* paired t-test over units (as in the paper) with Holm-Bonferroni correction
  across the whole contrast family;
* paired document-level bootstrap of the pooled micro-F1 difference
  (documents resampled within each unit, identically for both models), which
  gives a 95% CI that does not depend on having many seeds.

Example
-------
  python experiments/stats_v2.py --results-csv results/v2/results_target_ner_v2.csv \
      --target runs/clinical-synth-27b-n10/final \
      --baselines FacebookAI/xlm-roberta-large IIC/RigoBERTa-Clinical llange/xlm-roberta-large-spanish-clinical \
                  runs/real-seeds-cowese-matched/final \
      --label runs/clinical-synth-27b-n10/final=Flagship-27B FacebookAI/xlm-roberta-large=Control \
      --out-dir results/v2/stats
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def load_perdoc(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["doc"]] = (r["tp"], r["fp"], r["fn"])
    return out


def micro_f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def paired_bootstrap(units_a, units_b, n_boot, rng):
    """units_*: list (per unit) of arrays [n_docs, 3] aligned by document."""
    obs = micro_f1(*sum(u.sum(0) for u in units_a)) - micro_f1(*sum(u.sum(0) for u in units_b))
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        ta = np.zeros(3)
        tb = np.zeros(3)
        for ua, ub in zip(units_a, units_b):
            idx = rng.integers(0, len(ua), len(ua))
            ta += ua[idx].sum(0)
            tb += ub[idx].sum(0)
        diffs[b] = micro_f1(*ta) - micro_f1(*tb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = min(1.0, 2 * (min((diffs <= 0).sum(), (diffs >= 0).sum()) + 1) / (n_boot + 1))
    return obs, lo, hi, p_two


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-csv", required=True, nargs="+")
    ap.add_argument("--target", required=True)
    ap.add_argument("--baselines", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--label", nargs="*", default=[], help="model=ShortName")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out-dir", default="results/v2/stats")
    args = ap.parse_args()

    labels = dict(x.split("=", 1) for x in args.label)
    name = lambda m: labels.get(m, m)  # noqa: E731
    df = pd.concat([pd.read_csv(p) for p in args.results_csv], ignore_index=True)
    df["train_fraction"] = df["train_fraction"].astype(float).round(2)
    df["fold"] = df.get("fold", 0)
    df["unit"] = df["split_file"].astype(str) + "|f" + df["fold"].astype(str) + "|s" + df["seed"].astype(str)
    df = df.sort_values("timestamp").drop_duplicates(["model", "dataset", "train_fraction", "unit"], keep="last")
    if args.datasets:
        df = df[df["dataset"].isin(args.datasets)]
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- per-model summary -------------------------------------------------
    keep_models = {args.target, *args.baselines}
    df_summ = df[df["model"].isin(keep_models)]
    summ = (df_summ.groupby(["dataset", "train_fraction", "model"])["f1"]
              .agg(["mean", "std", "count"]).reset_index())
    summ["model_name"] = summ["model"].map(name)
    summ.to_csv(os.path.join(args.out_dir, "summary_by_model.csv"), index=False)

    # ---- contrasts ------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    rows = []
    for (ds, frac), g in df.groupby(["dataset", "train_fraction"]):
        tgt = g[g["model"] == args.target].set_index("unit")
        if tgt.empty:
            continue
        for base in args.baselines:
            bg = g[g["model"] == base].set_index("unit")
            common = sorted(set(tgt.index) & set(bg.index))
            if len(common) < 2:
                continue
            fa = tgt.loc[common, "f1"].astype(float).values
            fb = bg.loc[common, "f1"].astype(float).values
            t, p = stats.ttest_rel(fa, fb)
            ua, ub = [], []
            for u in common:
                pa = load_perdoc(tgt.loc[u, "perdoc_file"])
                pb = load_perdoc(bg.loc[u, "perdoc_file"])
                docs = sorted(set(pa) & set(pb))
                if docs:
                    ua.append(np.array([pa[d] for d in docs], dtype=float))
                    ub.append(np.array([pb[d] for d in docs], dtype=float))
            if ua:
                obs, lo, hi, pb_ = paired_bootstrap(ua, ub, args.n_boot, rng)
            else:
                obs = lo = hi = pb_ = float("nan")
            rows.append({"dataset": ds, "train_fraction": frac, "target": name(args.target),
                         "baseline": name(base), "n_units": len(common),
                         "mean_target": fa.mean(), "mean_baseline": fb.mean(),
                         "delta_pts": 100 * (fa.mean() - fb.mean()), "t": t, "p_ttest": p,
                         "pooled_delta_pts": 100 * obs, "boot_ci_low_pts": 100 * lo,
                         "boot_ci_high_pts": 100 * hi, "p_boot": pb_})
    res = pd.DataFrame(rows)
    if res.empty:
        print("No contrasts with at least two common units were found.")
        return
    full = res["train_fraction"] == 1.0
    res.loc[full, "p_holm_ttest"] = holm(res.loc[full, "p_ttest"].fillna(1).values)
    res.loc[full, "p_holm_boot"] = holm(res.loc[full, "p_boot"].fillna(1).values)
    res.to_csv(os.path.join(args.out_dir, "contrasts.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\nPer-model F1 (mean / SD over seed x fold units):")
    print(summ[["dataset", "train_fraction", "model_name", "mean", "std", "count"]].round(4).to_string(index=False))
    print("\nContrasts (Holm over the full-data family):")
    cols = ["dataset", "train_fraction", "baseline", "n_units", "delta_pts", "p_ttest", "p_holm_ttest",
            "boot_ci_low_pts", "boot_ci_high_pts", "p_holm_boot"]
    print(res[cols].round(4).to_string(index=False))
    print(f"\n[OK] {args.out_dir}/summary_by_model.csv\n[OK] {args.out_dir}/contrasts.csv")


if __name__ == "__main__":
    main()
