#!/usr/bin/env python3
"""Experiment 6 — Automated quality scores with a human-text reference and a second judge.

Sub-commands
------------
sample-real   Sample authentic seed notes per source (same truncation as the
              synthetic sample) so the judge has a reference level.
jev           Score a sample file with TypeSafe Jev-1.13 (reuses the rubric of
              scripts/run_jev_eval.py) and **flags failed calls** instead of
              silently storing the 3.0 fallback used by the original script.
judge2        Score the same notes with a second, generative judge through
              OpenRouter (default: Mistral-Small-24B-Instruct-2501), same rubric.
analyze       Means with 95% CIs per generator (REAL / 8B / 27B), Welch tests,
              and inter-judge agreement (Spearman, quadratic-weighted kappa).

Examples
--------
  export OPENROUTER_API_KEY=...
  python experiments/jev_reference_and_second_judge.py sample-real \
      --seeds-json "corpus/por_source/*_normalizado.json" --per-source 10 \
      --merge-with results/geval_sample_data_260.json --out results/v2/judge_sample.json
  python experiments/jev_reference_and_second_judge.py jev    --samples results/v2/judge_sample.json --out results/v2/jev_scores.csv
  python experiments/jev_reference_and_second_judge.py judge2 --samples results/v2/judge_sample.json --out results/v2/judge2_scores.csv
  python experiments/jev_reference_and_second_judge.py analyze --scores results/v2/jev_scores.csv results/v2/judge2_scores.csv \
      --out-dir results/v2/judges
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, iter_normalized_json, write_json  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))

DIMS = ["plausibilidad_clinica", "registro_profesional", "consistencia_interna", "completitud_documental"]


def rubric():
    from run_jev_eval import QUESTIONS_SCHEMA  # noqa: WPS433
    return QUESTIONS_SCHEMA


# --------------------------------------------------------------------------
def cmd_sample_real(a):
    rng = random.Random(a.seed)
    paths = sorted({p for g in a.seeds_json for p in glob.glob(os.path.expanduser(g))})
    by_src = {}
    for sid, txt, _src in iter_normalized_json(paths):
        name = sid.split("#")[0]
        if name in a.exclude_sources:
            continue  # restricted institutional notes must not be sent to an external API
        by_src.setdefault(name, []).append((sid, txt))
    out = []
    for src, items in sorted(by_src.items()):
        items = [x for x in items if len(x[1].strip()) > 10]
        for sid, txt in rng.sample(items, min(a.per_source, len(items))):
            out.append({"id": f"real_{sid}", "generator": "REAL", "dataset": src, "text": txt[:1500]})
    if a.merge_with:
        with open(a.merge_with, encoding="utf-8") as f:
            out = json.load(f) + out
    write_json(a.out, out)
    print(f"[OK] {len(out)} notes -> {a.out}")


# --------------------------------------------------------------------------
def _run_parallel(samples, fn, workers):
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, s): s for s in samples}
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 50 == 0:
                print(f"  {i}/{len(samples)} done")
    return rows


def cmd_jev(a):
    import run_jev_eval as rj  # noqa: WPS433
    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("Set OPENROUTER_API_KEY")
    samples = json.load(open(a.samples, encoding="utf-8"))

    def score(s):
        sc, conf, _usage, ok = rj.evaluate_note(s["text"], key)
        return {"id": s["id"], "generator": s["generator"], "dataset": s["dataset"], "judge": "jev-1.13",
                "api_ok": int(ok), **{d: (sc[d] if ok else np.nan) for d in DIMS},
                **{f"conf_{d}": conf[d] for d in DIMS}}

    df = pd.DataFrame(_run_parallel(samples, score, a.workers))
    df.to_csv(a.out, index=False)
    print(f"[OK] {a.out} ({int((df['api_ok'] == 0).sum())} failed calls stored as NaN)")


JUDGE_PROMPT = """Eres un médico evaluador. Lee la nota clínica y puntúa cada dimensión de 1 a 5 según su rúbrica.
Responde SOLO con JSON: {{"plausibilidad_clinica": n, "registro_profesional": n, "consistencia_interna": n, "completitud_documental": n}}

{rubric}

NOTA CLÍNICA:
\"\"\"{note}\"\"\""""


def cmd_judge2(a):
    import requests
    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("Set OPENROUTER_API_KEY")
    schema = rubric()
    rub = "\n\n".join(
        f"{d}: {schema[d]['instructions']}\n" + "\n".join(f"  {i + 1} = {c}" for i, c in enumerate(schema[d]["criteria"]))
        for d in DIMS)
    samples = json.load(open(a.samples, encoding="utf-8"))

    def score(s):
        payload = {"model": a.model, "temperature": 0, "max_tokens": 200,
                   "messages": [{"role": "user", "content": JUDGE_PROMPT.format(rubric=rub, note=s["text"])}]}
        for attempt in range(5):
            try:
                r = requests.post("https://openrouter.ai/api/v1/chat/completions", json=payload, timeout=60,
                                  headers={"Authorization": f"Bearer {key}"})
                if r.status_code == 200:
                    txt = r.json()["choices"][0]["message"]["content"]
                    m = re.search(r"\{.*\}", txt, re.S)
                    js = json.loads(m.group(0)) if m else {}
                    vals = {d: float(js[d]) if d in js and 1 <= float(js[d]) <= 5 else np.nan for d in DIMS}
                    ok = int(all(not np.isnan(v) for v in vals.values()))
                    return {"id": s["id"], "generator": s["generator"], "dataset": s["dataset"],
                            "judge": a.model, "api_ok": ok, **vals}
                time.sleep(2 ** attempt)
            except Exception:  # noqa: BLE001
                time.sleep(2 ** attempt)
        return {"id": s["id"], "generator": s["generator"], "dataset": s["dataset"], "judge": a.model,
                "api_ok": 0, **{d: np.nan for d in DIMS}}

    df = pd.DataFrame(_run_parallel(samples, score, a.workers))
    df.to_csv(a.out, index=False)
    print(f"[OK] {a.out} ({int((df['api_ok'] == 0).sum())} failed/unparsable)")


# --------------------------------------------------------------------------
def qwk(x, y, k=5):
    x = np.clip(np.rint(x), 1, k).astype(int) - 1
    y = np.clip(np.rint(y), 1, k).astype(int) - 1
    O = np.zeros((k, k))
    for i, j in zip(x, y):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return 1 - (W * O).sum() / (W * E).sum() if (W * E).sum() else np.nan


def cmd_analyze(a):
    from scipy import stats
    df = pd.concat([pd.read_csv(p) for p in a.scores], ignore_index=True)
    df = df[df["api_ok"] == 1]
    df["overall"] = df[DIMS].mean(axis=1)
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for (judge, gen), g in df.groupby(["judge", "generator"]):
        for d in DIMS + ["overall"]:
            v = g[d].dropna().values
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            rows.append({"judge": judge, "generator": gen, "dimension": d, "n": len(v), "mean": v.mean(),
                         "ci_low": v.mean() - 1.96 * se, "ci_high": v.mean() + 1.96 * se})
    means = pd.DataFrame(rows)
    means.to_csv(os.path.join(a.out_dir, "judge_means.csv"), index=False)

    tests = []
    for judge, g in df.groupby("judge"):
        for x, y in (("27B", "8B"), ("27B", "REAL"), ("8B", "REAL")):
            gx, gy = g[g.generator == x], g[g.generator == y]
            if gx.empty or gy.empty:
                continue
            for d in DIMS + ["overall"]:
                t, p = stats.ttest_ind(gx[d].dropna(), gy[d].dropna(), equal_var=False)
                tests.append({"judge": judge, "contrast": f"{x} - {y}", "dimension": d,
                              "delta": gx[d].mean() - gy[d].mean(), "welch_t": t, "p": p})
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(a.out_dir, "judge_tests.csv"), index=False)

    agree = []
    judges = sorted(df["judge"].unique())
    if len(judges) >= 2:
        piv = df.pivot_table(index="id", columns="judge", values=DIMS)
        for d in DIMS:
            sub = piv[d].dropna()
            if len(sub) > 5:
                rho = stats.spearmanr(sub[judges[0]], sub[judges[1]]).correlation
                agree.append({"dimension": d, "n": len(sub), "spearman": rho,
                              "qwk": qwk(sub[judges[0]].values, sub[judges[1]].values)})
    pd.DataFrame(agree).to_csv(os.path.join(a.out_dir, "judge_agreement.csv"), index=False)
    pd.set_option("display.width", 200)
    print(means.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    if agree:
        print(pd.DataFrame(agree).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample-real")
    s.add_argument("--seeds-json", nargs="+", required=True)
    s.add_argument("--per-source", type=int, default=10)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--merge-with", default=None, help="Existing synthetic sample JSON to append to")
    s.add_argument("--exclude-sources", nargs="*", default=["achs_pseudo"],
                   help="Seed sources never sent to the external judge (default: the restricted ACHS notes)")
    s.add_argument("--out", required=True)
    for name in ("jev", "judge2"):
        s = sub.add_parser(name)
        s.add_argument("--samples", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--workers", type=int, default=8)
        if name == "judge2":
            s.add_argument("--model", default="mistralai/mistral-small-24b-instruct-2501")
    s = sub.add_parser("analyze")
    s.add_argument("--scores", nargs="+", required=True)
    s.add_argument("--out-dir", default="results/v2/judges")
    a = ap.parse_args()
    {"sample-real": cmd_sample_real, "jev": cmd_jev, "judge2": cmd_judge2, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
