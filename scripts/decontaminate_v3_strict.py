#!/usr/bin/env python3
"""Strict non-exact v3 decontamination across Real Seeds, Synth 27B/8B (N=1,5,10), and CoWeSe.

Safeguards implemented:
1. Accent-free & __Mask__-free alphanumeric normalization (NFKD + ASCII lowercase + placeholder removal).
2. Reverse 8-gram containment audit against ALL test units of the 7 public benchmarks
   (excluding ALL matching copies across ClinText-SP rather than only a single best_seed).
3. Multi-signal fuzzy + n-gram audit against ALL CARMEN-I (500 docs) and ALL ACHS (1,787 docs),
   catching pseudonymized/masked variants below 0.50 8-gram containment.
4. Direct output scrubbing on every individual synthetic text AND CoWeSe document, in addition to
   seed + RAG-exemplar lineage exclusion.
5. Normalized global deduplication across sources and synthetic outputs.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import glob
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(1 << 30)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

MASK_RE = re.compile(r"__[a-z0-9_]+__", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def strip_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def norm_tokens(text: str) -> list[str]:
    if not text:
        return []
    s = MASK_RE.sub(" ", text)
    s = strip_accents(s).lower()
    return TOKEN_RE.findall(s)


def canon_str(toks: list[str]) -> str:
    return " ".join(toks)


def canon_sha1_from_str(cs: str) -> str:
    return hashlib.sha1(cs.encode("utf-8")).hexdigest()


def raw_sha1(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


def ngram_set(toks: list[str], n: int) -> set[tuple[str, ...]]:
    if len(toks) < n:
        return set()
    return set(zip(*(toks[i:] for i in range(n))))


def load_brat_texts(brat_dir: str) -> list[tuple[str, str]]:
    out = []
    for p in sorted(Path(brat_dir).glob("*.txt")):
        with open(p, encoding="utf-8", errors="ignore", newline="") as f:
            out.append((p.name, f.read()))
    return out


class EvalIndices:
    def __init__(self, carmen_dir: str, achs_dir: str):
        # 1. Public 7 test sets (8-gram index)
        self.pub_inv8: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self.pub_grams8: dict[str, set[tuple[str, ...]]] = {}
        self.pub_ds: dict[str, str] = {}
        self.pub_toklen: dict[str, int] = {}

        # 2. CARMEN-I (all docs: 8-gram + 5-gram)
        self.carmen_inv8: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self.carmen_inv5: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self.carmen_g8: dict[str, set] = {}
        self.carmen_g5: dict[str, set] = {}

        # 3. ACHS (all docs: 8-gram + 4-gram + token set + canon_str)
        self.achs_inv8: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self.achs_inv4: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self.achs_g8: dict[str, set] = {}
        self.achs_g4: dict[str, set] = {}
        self.achs_tokset: dict[str, set[str]] = {}
        self.achs_cstr: dict[str, str] = {}

        self._load_public_tests()
        self._load_carmen(carmen_dir)
        self._load_achs(achs_dir)

    def _add_pub_unit(self, ds: str, uid: str, text: str) -> None:
        toks = norm_tokens(text)
        if len(toks) < 10:
            return
        g8 = ngram_set(toks, 8)
        if not g8:
            return
        self.pub_grams8[uid] = g8
        self.pub_ds[uid] = ds
        self.pub_toklen[uid] = len(toks)
        for g in g8:
            self.pub_inv8[g].append(uid)

    def _load_public_tests(self) -> None:
        import benchmark as bm
        from datasets import load_dataset

        for ds in ["cantemist", "livingner1", "pharmaconer", "meddocan", "distemist"]:
            cfg = bm.DATASETS[ds]
            hf_split = bm._hf_load(cfg["hf_name"], cfg["hf_config"], cfg["test_split"])
            schema = cfg["schema"] if cfg["schema"] != "auto" else bm._detect_schema(hf_split)
            loader = bm._from_token_cls if schema == "token_cls" else bm._from_bigbio_kb
            toks, _ = loader(hf_split)
            for i, sent in enumerate(toks):
                self._add_pub_unit(ds, f"{ds}:test:{i}", " ".join(sent))

        for ds in ["caresA", "caresC"]:
            hf_split = load_dataset(f"IIC/{ds}", split="test")
            col = "text" if "text" in hf_split.column_names else hf_split.column_names[0]
            for i, t in enumerate(hf_split[col]):
                self._add_pub_unit(ds, f"{ds}:test:{i}", str(t))

        counts = Counter(self.pub_ds.values())
        print(f"[Index] Public test units (>=10 tok): {dict(counts)} | 8-grams={len(self.pub_inv8):,}", flush=True)

    def _load_carmen(self, carmen_dir: str) -> None:
        if not carmen_dir or not os.path.isdir(carmen_dir):
            print(f"[SKIP] CARMEN-I directory not found ({carmen_dir}); skipping restricted corpus.", flush=True)
            return
        docs = load_brat_texts(carmen_dir)
        for name, text in docs:
            toks = norm_tokens(text)
            g8 = ngram_set(toks, 8)
            g5 = ngram_set(toks, 5)
            if not g5:
                continue
            self.carmen_g8[name] = g8
            self.carmen_g5[name] = g5
            for g in g8:
                self.carmen_inv8[g].append(name)
            for g in g5:
                self.carmen_inv5[g].append(name)
        print(f"[Index] CARMEN-I docs: {len(self.carmen_g5):,}", flush=True)

    def _load_achs(self, achs_dir: str) -> None:
        if not achs_dir or not os.path.isdir(achs_dir):
            print(f"[SKIP] ACHS directory not found ({achs_dir}); skipping restricted corpus.", flush=True)
            return
        docs = load_brat_texts(achs_dir)
        for name, text in docs:
            toks = norm_tokens(text)
            g8 = ngram_set(toks, 8)
            g4 = ngram_set(toks, 4)
            if not g4:
                continue
            self.achs_g8[name] = g8
            self.achs_g4[name] = g4
            self.achs_tokset[name] = set(toks)
            self.achs_cstr[name] = canon_str(toks)
            for g in g8:
                self.achs_inv8[g].append(name)
            for g in g4:
                self.achs_inv4[g].append(name)
        print(f"[Index] ACHS docs: {len(self.achs_g4):,}", flush=True)

    def match_public(self, toks: list[str], g8: set | None = None) -> str | None:
        if g8 is None:
            g8 = ngram_set(toks, 8)
        if not g8:
            return None
        hits: dict[str, int] = defaultdict(int)
        inv = self.pub_inv8
        for g in g8:
            uids = inv.get(g)
            if uids:
                for u in uids:
                    hits[u] += 1
        for u, cnt in hits.items():
            if self.pub_toklen[u] < 12 and cnt < 3:
                continue
            if (cnt / len(self.pub_grams8[u])) >= 0.50:
                return self.pub_ds[u]
        return None

    def match_carmen(self, toks: list[str], g8: set | None = None) -> str | None:
        if g8 is None:
            g8 = ngram_set(toks, 8)
        n8 = len(g8)
        if n8:
            hits8: dict[str, int] = defaultdict(int)
            for g in g8:
                names = self.carmen_inv8.get(g)
                if names:
                    for nm in names:
                        hits8[nm] += 1
            for nm, cnt in hits8.items():
                denom = len(self.carmen_g8[nm])
                if denom > 0 and (cnt / denom) >= 0.25:
                    return f"carmen_i:{nm}"

        g5 = ngram_set(toks, 5)
        n5 = len(g5)
        if n5:
            hits5: dict[str, int] = defaultdict(int)
            for g in g5:
                names = self.carmen_inv5.get(g)
                if names:
                    for nm in names:
                        hits5[nm] += 1
            for nm, cnt in hits5.items():
                denom = n5 + len(self.carmen_g5[nm])
                if denom > 0 and ((2.0 * cnt) / denom) >= 0.35:
                    return f"carmen_i:{nm}"
        return None

    def match_achs(self, toks: list[str], g8: set | None = None, cs: str | None = None) -> str | None:
        if g8 is None:
            g8 = ngram_set(toks, 8)
        if len(g8):
            hits8: dict[str, int] = defaultdict(int)
            for g in g8:
                names = self.achs_inv8.get(g)
                if names:
                    for nm in names:
                        hits8[nm] += 1
            for nm, cnt in hits8.items():
                denom = len(self.achs_g8[nm])
                if denom > 0 and (cnt / denom) >= 0.50:
                    return f"achs:{nm}"

        g4 = ngram_set(toks, 4)
        n4 = len(g4)
        if not n4:
            return None
        hits4: dict[str, int] = defaultdict(int)
        for g in g4:
            names = self.achs_inv4.get(g)
            if names:
                for nm in names:
                    hits4[nm] += 1
        if not hits4:
            return None

        tokset = set(toks)
        seq_cands = []
        for nm, cnt in hits4.items():
            denom4 = n4 + len(self.achs_g4[nm])
            s4 = ((2.0 * cnt) / denom4) if denom4 > 0 else 0.0
            if s4 >= 0.35:
                return f"achs:{nm}"
            other_tok = self.achs_tokset[nm]
            jac = len(tokset & other_tok) / len(tokset | other_tok)
            if jac >= 0.55:
                return f"achs:{nm}"
            if s4 >= 0.18:
                seq_cands.append((s4, nm))

        if seq_cands:
            seq_cands.sort(reverse=True)
            if cs is None:
                cs = canon_str(toks)
            for _s4, nm in seq_cands[:5]:
                if difflib.SequenceMatcher(None, cs, self.achs_cstr[nm]).ratio() >= 0.60:
                    return f"achs:{nm}"
        return None

    def check_all(self, text: str) -> tuple[str | None, list[str], set, str]:
        toks = norm_tokens(text)
        g8 = ngram_set(toks, 8)
        cs = canon_str(toks)
        pub = self.match_public(toks, g8)
        if pub:
            return pub, toks, g8, cs
        carm = self.match_carmen(toks, g8)
        if carm:
            return "carmen_i", toks, g8, cs
        achs = self.match_achs(toks, g8, cs)
        if achs:
            return "achs", toks, g8, cs
        return None, toks, g8, cs


def process_real_seeds(idx: EvalIndices, por_source_dir: Path, out_csv: Path) -> tuple[set[str], dict]:
    files = sorted(por_source_dir.glob("*_normalizado.json"))
    seen_csha: set[str] = set()
    excluded_hashes: set[str] = set()
    rows = []
    report_sources = {}

    totals = Counter()
    for jf in files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        default_src = data.get("metadata", {}).get("name", jf.stem.replace("_normalizado", ""))
        src_key = jf.stem.replace("_normalizado", "")
        texts = data.get("texts", [])

        st = Counter()
        st["raw"] = len(texts)
        for item in texts:
            t = (item.get("text", "") if isinstance(item, dict) else str(item)).strip()
            item_src = (item.get("source", default_src) if isinstance(item, dict) else default_src)
            if len(t.split()) < 15:
                st["short_lt15w"] += 1
                continue

            match, toks, _g8, cs = idx.check_all(t)
            csha = canon_sha1_from_str(cs)
            rsha = raw_sha1(t)

            if match is not None:
                excluded_hashes.add(csha)
                excluded_hashes.add(rsha)
                st[f"excl_{match}"] += 1
                st["excl_total"] += 1
                continue

            if csha in seen_csha:
                st["norm_dup_cross_corpus"] += 1
                continue

            seen_csha.add(csha)
            st["kept_clean"] += 1
            rows.append({
                "text": t,
                "source_source": item_src,
                "corpus_origen": str(jf.as_posix()),
            })

        report_sources[src_key] = dict(st)
        for k, v in st.items():
            totals[k] += v
        print(f"[RealSeeds] {src_key:22s}: raw={st['raw']:6d} short={st['short_lt15w']:4d} "
              f"dup={st['norm_dup_cross_corpus']:5d} excl={st['excl_total']:4d} kept={st['kept_clean']:6d}", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["text", "source_source", "corpus_origen"])
        w.writeheader()
        w.writerows(rows)

    print(f"[RealSeeds] TOTAL kept={len(rows):,}, excluded_hashes={len(excluded_hashes):,}", flush=True)
    return excluded_hashes, {"sources": report_sources, "totals": dict(totals)}


def process_synthetic_dir(
    idx: EvalIndices,
    excluded_hashes: set[str],
    synth_dir: Path,
    out_prefix: str,
    label: str,
) -> dict:
    if not synth_dir.is_dir():
        print(f"[{label}] [SKIP] Directory not found ({synth_dir}); skipping.", flush=True)
        return {"skipped": True, "sources": {}, "totals": {}, "counts": {"n10": 0, "n5": 0, "n1": 0}}
    files = sorted(p for p in synth_dir.glob("sintetico_*.json") if not p.name.endswith("_checkpoint.json"))
    if not files:
        print(f"[{label}] [SKIP] No sintetico_*.json files in {synth_dir}; skipping.", flush=True)
        return {"skipped": True, "sources": {}, "totals": {}, "counts": {"n10": 0, "n5": 0, "n1": 0}}
    seen_csha_all: set[str] = set()
    rows_n1, rows_n5, rows_n10 = [], [], []
    per_source = {}
    totals = Counter()

    for jf in files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        corpus_input = data.get("metadata", {}).get("corpus_input", jf.stem)
        default_src = jf.stem.replace("sintetico_", "")
        st = Counter()

        for doc in data.get("documents", []):
            src_txt = (doc.get("source_text") or "").strip()
            gen_list = doc.get("generated_texts") or []
            doc_src = doc.get("source_source") or default_src
            st["seeds_total"] += 1
            st["gen_raw"] += len(gen_list)

            # Check seed text against excluded hashes AND live eval indices
            seed_csha = canon_sha1_from_str(canon_str(norm_tokens(src_txt)))
            seed_rsha = raw_sha1(src_txt)
            seed_hit = None
            if seed_csha in excluded_hashes or seed_rsha in excluded_hashes:
                seed_hit = "excluded_seed_list"
            else:
                m_seed, _, _, _ = idx.check_all(src_txt)
                if m_seed is not None:
                    seed_hit = f"direct_seed:{m_seed}"
                    excluded_hashes.add(seed_csha)
                    excluded_hashes.add(seed_rsha)

            if seed_hit is not None:
                st["dropped_seed_docs"] += 1
                st["dropped_gen_by_seed"] += len(gen_list)
                continue

            # Check RAG exemplars
            rag_hit = None
            for rt in (doc.get("retrieved") or []):
                rt_s = (rt or "").strip()
                if not rt_s:
                    continue
                rc = canon_sha1_from_str(canon_str(norm_tokens(rt_s)))
                rr = raw_sha1(rt_s)
                if rc in excluded_hashes or rr in excluded_hashes:
                    rag_hit = "excluded_rag_list"
                    break
                m_rag, _, _, _ = idx.check_all(rt_s)
                if m_rag is not None:
                    rag_hit = f"direct_rag:{m_rag}"
                    excluded_hashes.add(rc)
                    excluded_hashes.add(rr)
                    break

            if rag_hit is not None:
                st["dropped_rag_docs"] += 1
                st["dropped_gen_by_rag"] += len(gen_list)
                continue

            # Filter individual synthetic outputs
            kept_for_seed = 0
            for gt in gen_list:
                t = (gt or "").strip()
                if len(t.split()) < 20:
                    st["dropped_short_gen"] += 1
                    continue
                m_out, toks, _g8, cs = idx.check_all(t)
                if m_out is not None:
                    st[f"dropped_out_{m_out}"] += 1
                    st["dropped_out_leak"] += 1
                    continue
                csha = canon_sha1_from_str(cs)
                if csha in seen_csha_all:
                    st["dropped_norm_dup"] += 1
                    continue
                seen_csha_all.add(csha)
                row = {"text": t, "source_source": doc_src, "corpus_origen": corpus_input}
                rows_n10.append(row)
                if kept_for_seed < 5:
                    rows_n5.append(row)
                    st["kept_n5"] += 1
                if kept_for_seed < 1:
                    rows_n1.append(row)
                    st["kept_n1"] += 1
                kept_for_seed += 1
                st["kept_n10"] += 1

        per_source[default_src] = dict(st)
        for k, v in st.items():
            totals[k] += v
        print(f"[{label}] {default_src:22s}: gen_raw={st['gen_raw']:6d} drop_seed={st['dropped_gen_by_seed']:6d} "
              f"drop_rag={st['dropped_gen_by_rag']:6d} drop_out={st['dropped_out_leak']:4d} "
              f"drop_dup={st['dropped_norm_dup']:5d} -> kept N10={st['kept_n10']:6d} N5={st['kept_n5']:6d} N1={st['kept_n1']:5d}", flush=True)

    for tag, rows in [("__v3clean.csv", rows_n10), ("_n5__v3clean.csv", rows_n5), ("_n1__v3clean.csv", rows_n1)]:
        p = Path(f"{out_prefix}{tag}")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["text", "source_source", "corpus_origen"])
            w.writeheader()
            w.writerows(rows)
        print(f"[{label}] Wrote {p} ({len(rows):,} rows)", flush=True)

    return {
        "sources": per_source,
        "totals": dict(totals),
        "counts": {"n10": len(rows_n10), "n5": len(rows_n5), "n1": len(rows_n1)},
    }


def process_cowese(idx: EvalIndices, in_csv: Path, out_csv: Path) -> dict:
    if not in_csv.is_file():
        print(f"[CoWeSe] [SKIP] Input CSV not found ({in_csv}); skipping.", flush=True)
        return {"skipped": True, "total": 0, "kept": 0, "dropped": {}}
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    total = kept = 0
    dropped = Counter()
    seen_csha: set[str] = set()

    with open(in_csv, encoding="utf-8", newline="") as fin, open(out_csv, "w", encoding="utf-8", newline="") as fout:
        r = csv.DictReader(fin)
        w = csv.DictWriter(fout, fieldnames=["text", "source_source", "corpus_origen"])
        w.writeheader()
        for row in r:
            total += 1
            t = (row.get("text") or "").strip()
            if not t:
                dropped["empty"] += 1
                continue
            m, _toks, _g8, cs = idx.check_all(t)
            if m is not None:
                dropped[m] += 1
                dropped["total_leak"] += 1
                continue
            csha = canon_sha1_from_str(cs)
            if csha in seen_csha:
                dropped["norm_dup"] += 1
                continue
            seen_csha.add(csha)
            w.writerow({
                "text": t,
                "source_source": row.get("source_source", "cowese"),
                "corpus_origen": row.get("corpus_origen", "CoWeSe"),
            })
            kept += 1

    print(f"[CoWeSe] total={total:,} kept={kept:,} dropped={dict(dropped)}", flush=True)
    return {"total": total, "kept": kept, "dropped": dict(dropped)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carmen-dir", default="~/datasets/carmen/CARMEN-I/ann/masked/ner")
    ap.add_argument("--achs-dir", default="~/datasets/achs/masked_achs-privacy_corpus")
    ap.add_argument("--cowese-csv", default="data/cowese/cowese_prepared.csv")
    ap.add_argument("--report-out", default="results/v3_audit/decontam_v3_report.json")
    args = ap.parse_args()

    idx = EvalIndices(os.path.expanduser(args.carmen_dir), os.path.expanduser(args.achs_dir))

    excl_hashes, real_report = process_real_seeds(
        idx, Path("corpus/por_source"), Path("corpus_gigante/maestro_real_seeds__v3clean.csv")
    )
    r27b = process_synthetic_dir(
        idx, excl_hashes, Path("corpus/sinteticos_qwen3.8_27b"),
        "corpus_gigante/maestro_qwen3.8_27b", "Synth27B"
    )
    r8b = process_synthetic_dir(
        idx, excl_hashes, Path("corpus/sinteticos_qwen3_8b"),
        "corpus_gigante/maestro_qwen3_8b", "Synth8B"
    )
    rcowese = process_cowese(
        idx, Path(os.path.expanduser(args.cowese_csv)), Path("runs/v3_clean/cowese_prepared__v3clean.csv")
    )

    rep_path = Path(args.report_out)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "excluded_seed_hashes_count": len(excl_hashes),
        "real_seeds": real_report,
        "synth_27b": r27b,
        "synth_8b": r8b,
        "cowese": rcowese,
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved report to {rep_path}", flush=True)


if __name__ == "__main__":
    main()
