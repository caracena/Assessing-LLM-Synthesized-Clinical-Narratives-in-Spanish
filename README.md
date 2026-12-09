# Assessing LLM-Synthesized Clinical Narratives in Spanish

Official replication repository for the paper **"Assessing LLM-Synthesized Clinical Narratives in Spanish"**.

This repository contains the code and configurations required to reproduce the paper's pipeline:
1. Downloading and normalizing all 13 Spanish clinical seed corpora — the 12 open `ClinText-SP` collections (`30,955` seeds) plus the ACHS occupational emergency seed corpus `achs_pseudo` (`2,841` train-only normalized seeds; `33,796` candidate seeds in total) — alongside the general biomedical web anchor `CoWeSe` (`251,548` documents).
2. Generating multi-density synthetic clinical narratives (`N = 1, 5, 10`) via vLLM (`Qwen/Qwen3-8B` and `Qwen/Qwen3.8-27B`) with intra-source RAG retrieval, SBERT semantic filtering, deduplication, and `CoWeSe` replay mixing.
3. Continual Pre-Training (CPT) of `FacebookAI/xlm-roberta-large` using Masked Language Modeling (MLM).
4. Downstream multi-seed fine-tuning and evaluation across 9 Spanish biomedical and clinical benchmarks (`ACHS`, `CARMEN-I`, `CANTEMIST`, `DisTEMIST`, `PharmaCoNER`, `MedDoCan`, `LivingNER1`, `CARES-A`, `CARES-C`) plus low-resource sample efficiency (`10%`, `25%`, `50%`, `100%`).
5. Empirical privacy and PII leakage audits, lexical diversity and specialized clinical terminology metrics, intra-seed medical concept expansion, statistical hypothesis testing, and blinded clinical quality assessment with `TypeSafe Jev-1.13`.

> Output directories (`results/` and `figures/`) are not pre-populated in this repository; they are generated locally when running the pipeline.

---

## Pre-trained Models Status

> **Note:** Continually pre-trained encoder checkpoints (`xlm-roberta-large` trained on `Qwen-3-8B` and `Qwen-3.8-27B` synthetic corpora, density ablations, and control models) are pending public release on Hugging Face upon manuscript publication (and available upon reasonable request during peer review). All code and configurations needed to replicate the full training and evaluation pipeline from scratch are provided below.

---

## Repository Structure

```text
Assessing-LLM-Synthesized-Clinical-Narratives-in-Spanish/
├── README.md                              # Step-by-step replication guide
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── corpus_config_v2.yaml                  # 13 clinical seed normalization config
├── .env.example                           # Environment template (no API keys stored)
├── .gitignore
├── configs/
│   ├── dataset_registry.yaml              # Catalog of seed corpora & downstream benchmarks
│   ├── seeds/
│   │   ├── achs_pseudo__train_only.json   # Leak-free train-only seed IDs for ACHS
│   │   └── achs_pseudo_to_masked_mapping.json # Mapping between ACHS pseudo and BRAT IDs
│   └── splits/
│       ├── achs__seed42.json              # Fixed 80/10/10 ACHS split IDs (seed42)
│       ├── achs__5fold.json               # Stratified 5-fold CV splits for ACHS NER
│       ├── carmen_i__seed42.json          # Fixed 80/10/10 CARMEN-I split IDs (seed42)
│       └── carmen_i__5fold.json           # Stratified 5-fold CV splits for CARMEN-I NER
├── experiments/                           # Strict v2/v3 audit, compute-matching & 5-fold eval suite
│   ├── audit_seed_test_overlap.py         # Seed-to-evaluation overlap diagnostics
│   ├── audit_synthetic_overlap_v2.py      # 3-gram novelty, carryover & concept density audit
│   ├── common.py                          # Shared BRAT, normalization & shingle utilities
│   ├── jev_reference_and_second_judge.py  # Dual-judge (Jev-1.13 + Mistral-Small-24B) + REAL notes
│   ├── make_splits.py                     # Stratified 5-fold and quarantined split generator
│   ├── match_compute.py                   # Optimizer-step matching across CPT corpora
│   ├── ner_eval_v2.py                     # Corrected word-level BRAT NER trainer/evaluator
│   └── stats_v2.py                        # Paired t-tests (Holm-Bonferroni) & document bootstrap CIs
└── scripts/
    ├── dataset_registry.py                # Dataset catalog & train-only seed extraction
    ├── corpus_normalizer.py               # Corpus normalization helper
    ├── normalize_corpora.py               # Step 1: Download & normalize clinical seed corpora
    ├── preparar_cowese.py                 # Step 1: Prepare CoWeSe biomedical web anchor
    ├── corpus_pipeline_v3.py              # Step 2: vLLM synthetic generation + RAG + SBERT filters
    ├── reconstruir_maestro.py             # Step 2: Deduplicate synthetic texts into master CSV
    ├── mix_corpus.py                      # Step 2: Combine clinical/synthetic CSV with CoWeSe
    ├── build_ablation_density_corpus.py   # Step 2: Construct N=1 and N=5 density ablations
    ├── build_corpus_real_seeds.py         # Step 2: Construct Real Seeds control (Appendix B)
    ├── decontaminate_v3_strict.py         # Step 2.5: Strict NFKD/mask-free test decontamination
    ├── verify_v3_zero_leakage.py          # Step 2.5: Mandatory assert TOTAL_LEAKS == 0 verifier
    ├── pretraining_mlm.py                 # Step 3: Continual Pre-Training (MLM)
    ├── benchmark.py                       # Step 4: Public Hugging Face NER benchmarks
    ├── benchmark_cls.py                   # Step 4: Clinical sequence classification (CARES-A/C)
    ├── finetune_eval.py                   # Step 4: Local BRAT NER benchmarks (legacy)
    ├── eval_suite.sh                      # Step 4: Full 9-benchmark evaluation wrapper
    ├── analyze_privacy_memorization.py    # Step 5: Verbatim k-gram overlap & LCS audit (Figs. 7-8)
    ├── audit_pii_leakage.py               # Step 5: PII/PHI pattern leakage audit (Table 6)
    ├── analyze_corpus_diversity.py        # Step 5: Lexical richness & terminology audit (Fig. 4)
    ├── analyze_clinical_novelty.py        # Step 5: Intra-seed Self-BLEU-4 & concept novelty (Fig. 9)
    ├── extract_geval_sample_5200.py       # Step 5: Balanced sampling for Jev-1.13 evaluation
    ├── run_jev_eval.py                    # Step 5: Blinded clinical eval via OpenRouter (Fig. 5)
    └── analyze_significance_and_plots.py  # Step 5: Paired t-tests, Holm-Bonferroni & Figs. 1, 2, 6
```

---

## Step 0 — Environment Setup

Python 3.10+ and CUDA-capable GPUs (BF16 recommended, e.g., NVIDIA A100/H100) are recommended for synthetic generation, continual pre-training, and downstream fine-tuning.

```bash
git clone https://github.com/caracena/Assessing-LLM-Synthesized-Clinical-Narratives-in-Spanish.git
cd Assessing-LLM-Synthesized-Clinical-Narratives-in-Spanish

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> `requirements.txt` pins `datasets>=2.18.0,<4.0.0` because `PlanTL-GOB-ES/cantemist-ner` and `PlanTL-GOB-ES/pharmaconer` use script-backed loaders deprecated in `datasets>=4.0`.

To run local LLM synthetic generation with vLLM, install `vllm` matching your CUDA environment (tested with `vllm 0.21.0`; `>=0.17.0` is required for `Qwen/Qwen3-8B` and `Qwen/Qwen3.8-27B`'s `qwen3_5` Gated DeltaNet architecture):

```bash
pip install "vllm>=0.17.0"
```

### API Keys (Optional / Step 5 Clinical Judge Only)

No API keys are committed in this repository. An `OPENROUTER_API_KEY` environment variable is **only required** if you re-run the blinded `TypeSafe Jev-1.13` clinical evaluation in Step 5.3:

```bash
cp .env.example .env
export OPENROUTER_API_KEY="your_openrouter_api_key"
```

---

## Step 1 — Downloading & Normalizing Source Datasets

### 1.1 Public Clinical Seeds & Downstream Benchmarks

The 12 public clinical seed collections are loaded automatically from [`IIC/ClinText-SP`](https://huggingface.co/datasets/IIC/ClinText-SP) on Hugging Face (`atadolcc`, `adolescere`, `cardioccc`, `reccmi`, `cantemist`, `cares`, `chilean_waiting_list`, `e3c`, `jart`, `livingner`, `meddoplace`, `spaccc`).

All 7 public downstream benchmarks are also fetched automatically from Hugging Face via `datasets`:
- **NER**: `cantemist`, `distemist`, `pharmaconer`, `meddocan`, `livingner1`
- **Classification**: `caresA`, `caresC`

### 1.2 Restricted / Institutional Corpora (`CARMEN-I` and the Two `ACHS` Corpora)

Three restricted institutional corpora are registered in `configs/dataset_registry.yaml` and cannot be redistributed here. In particular, the study uses **two distinct datasets from *Asociación Chilena de Seguridad* (ACHS)** across different stages of the pipeline (`achs_pseudo` for synthetic seed expansion in Steps 1–2 and `achs` for BRAT NER evaluation in Step 4), with explicit cross-corpus quarantine to prevent train/test leakage:

| Registry Key | Pipeline Role | Source / Citation | Local Path | Volume, Split & Anti-Leakage Quarantine |
| :--- | :--- | :--- | :--- | :--- |
| **`achs_pseudo`** | **Generation seeds** (Steps 1–2 only) | Aracena et al. (*ClinicalNLP@NAACL 2024*) | `~/datasets/ACHS_pseudo` | `2,869` de-identified plain-text reports (`1,486` `admission_*` + `1,383` `medical_*`). Filtered to `2,847` train-only seeds via `configs/seeds/achs_pseudo__train_only.json` (`2,841` active normalized seeds after removing `6` empty/ultra-short files), yielding `28,376` (`27B`, `28,374` deduplicated) and `26,716` (`8B`, `26,714` deduplicated) synthetic notes at `N=10`, plus `2,816` authentic seeds (`>= 15` words) in the Appendix B control. All `740` cross-corpus `ACHS_pseudo`–BRAT matches are catalogued in `configs/seeds/achs_pseudo_to_masked_mapping.json`. |
| **`achs`** | **Downstream NER benchmark** (Step 4 only) | Dunstan et al. (*BMC Med. Inform. Decis. Mak. 2024*) | `~/datasets/achs/masked_achs-privacy_corpus` | **`1,787` BRAT-annotated anamneses** (`.txt` + `.ann` across `Body_Part`, `Disease`, `Medication`, `First_Name`), evaluated strictly in Step 4 (`finetune_eval.py --dataset achs`) using the quarantined 80/10/10 split `configs/splits/achs__seed42.json` (**`1,429` train / `179` val / `179` test**). To guarantee `0%` leakage from generation seeds, all `742` BRAT notes overlapping `ACHS_pseudo` are restricted to `train`, and `val`/`test` are drawn exclusively from the `1,045` non-overlapping records. |
| **`carmen_i`** | **Unseen external NER benchmark** (Step 4 only) | Lima-López et al. (2025), via [PhysioNet](https://physionet.org/) | `~/datasets/carmen/CARMEN-I/ann/masked/ner` | **`500` BRAT-annotated hospital EHR records** evaluated under the fixed 80/10/10 split `configs/splits/carmen_i__seed42.json` (**`400` train / `50` val / `50` test** across 6 entity types; pass `--data-dir` to `finetune_eval.py` if unpacked inside a versioned PhysioNet directory). Completely excluded from seed generation and continual pre-training (`0` seeds). |

When `~/datasets/ACHS_pseudo` is available locally, materialize the quarantined train-only generation seeds (`2,847` files) before running `normalize_corpora.py`:

```bash
python scripts/dataset_registry.py --seeds achs_pseudo --out ~/datasets/ACHS_pseudo_seeds --style normalize_case
```

If you do not have access to `CARMEN-I` or the two `ACHS` corpora, all scripts in Steps 1–5 skip missing local restricted folders gracefully and run cleanly across the 12 public `ClinText-SP` seed sources and 7 public benchmarks.

### 1.3 Normalize Seed Corpora

Normalize the seed collections configured in `corpus_config_v2.yaml` into `corpus/por_source/<source>_normalizado.json` (absent `achs_pseudo` is skipped automatically if unavailable):

```bash
python scripts/normalize_corpora.py
```

### 1.4 Prepare the `CoWeSe` Scientific Background Anchor

Download `CoWeSe.txt` from Zenodo ([https://zenodo.org/records/5513237](https://zenodo.org/records/5513237), DOI: `10.5281/zenodo.5513237`) using a web browser (Zenodo returns `HTTP 403` to non-browser `curl`/`wget` clients), place it at `data/cowese/CoWeSe.txt`, and group sentences into `251,548` pseudo-documents (25 consecutive sentences per block):

```bash
python scripts/preparar_cowese.py \
  --input data/cowese/CoWeSe.txt \
  --output data/cowese/cowese_prepared.csv \
  --target-docs 251548 \
  --sentences-per-doc 25 \
  --seed 42
```

---

## Step 2 — Synthetic Corpus Generation & Corpus Assembly

### 2.1 Start Local vLLM Inference Server

Serve either open-weight generator using an OpenAI-compatible vLLM endpoint (under BF16 precision). Hardware & environment notes:
- **VRAM sizing**: `Qwen/Qwen3-8B` runs comfortably on 24–48 GB GPUs (`~16 GB` BF16 weights + KV cache); `Qwen/Qwen3.8-27B` requires `~55+ GB` (`80–96 GB` A100/H100 or `--tensor-parallel-size 2`).
- **Environment flags**: Set `export VLLM_USE_FLASHINFER_SAMPLER=0` on hosts without `ninja` installed to avoid FlashInfer JIT build errors, and `export CUDA_DEVICE_ORDER=PCI_BUS_ID` on servers with mixed GPU models.

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Generator 1: Qwen-3-8B
vllm serve Qwen/Qwen3-8B \
  --served-model-name qwen3_8b Qwen/Qwen3-8B \
  --port 8000 \
  --max-model-len 8192 \
  --dtype bfloat16 \
  --trust-remote-code

# Generator 2: Qwen-3.8-27B
vllm serve Qwen/Qwen3.8-27B \
  --served-model-name qwen3.8_27b Qwen/Qwen3.8-27B \
  --port 8000 \
  --max-model-len 8192 \
  --dtype bfloat16 \
  --trust-remote-code
```

### 2.2 Generate Synthetic Narratives (`N = 10` variants per seed)

Run `scripts/corpus_pipeline_v3.py` across normalized seed files using intra-source RAG (`k = 3`) and triple SBERT semantic filtering (`paraphrase-multilingual-mpnet-base-v2`, `tau_copy = 0.90`, `tau_div = 0.40`, `tau_pair = 0.95`):

```bash
for NORM_JSON in corpus/por_source/*_normalizado.json; do
  SRC=$(basename "$NORM_JSON" _normalizado.json)
  python scripts/corpus_pipeline_v3.py \
    --normalized-corpus "$NORM_JSON" \
    --output-prefix "corpus/sinteticos_qwen3.8_27b/sintetico_${SRC}" \
    --endpoints http://localhost:8000/v1 \
    --model-path qwen3.8_27b \
    --n-per-doc 10 \
    --max-concurrent 16 \
    --temperature 0.9 \
    --top-p 0.95 \
    --k-retrieved 3 \
    --umbral-copia 0.90 \
    --umbral-divergencia 0.40 \
    --umbral-pairwise 0.95
done
```

For `Qwen-3-8B`, point `--output-prefix` to `corpus/sinteticos/sintetico_${SRC}` and `--model-path` to `qwen3_8b`.

### 2.3 Deduplicate & Assemble Training Corpora

Build the deduplicated synthetic CSV (`Pure-Synth 27B`) and mix it with the `251,548` `CoWeSe` documents (`Flagship 27B`, `N = 10`):

```bash
# 1. Deduplicate synthetic outputs -> Pure-Synth 27B CSV (334,102 docs across 13 sources)
python scripts/reconstruir_maestro.py \
  --model qwen3.8_27b \
  --output corpus_gigante/maestro_qwen3.8_27b.csv

# 2. Mix synthetic corpus with CoWeSe -> Flagship 27B CSV (585,650 docs)
python scripts/mix_corpus.py \
  --synthetic corpus_gigante/maestro_qwen3.8_27b.csv \
  --external data/cowese/cowese_prepared.csv \
  --output corpus_gigante/corpus_train_27b_n10_cowese.csv \
  --seed 42
```

*(Run the same two steps with `--model qwen3_8b` to produce `corpus_gigante/maestro_qwen3_8b.csv` and `Flagship 8B`.)*

### 2.4 Build Ablation & Control Corpora

- **Density Ablations (`N = 1`, `N = 5`)**:
  ```bash
  python scripts/build_ablation_density_corpus.py \
    --n-per-doc 5 \
    --input-dir corpus/sinteticos_qwen3.8_27b \
    --output corpus_gigante/maestro_27b_n5.csv

  python scripts/mix_corpus.py \
    --synthetic corpus_gigante/maestro_27b_n5.csv \
    --external data/cowese/cowese_prepared.csv \
    --output corpus_gigante/corpus_train_27b_n5_cowese.csv \
    --seed 42
  ```
- **Pure-Synth 27B (`0` CoWeSe)**: Pass `corpus_gigante/maestro_qwen3.8_27b.csv` directly to `scripts/pretraining_mlm.py`.
- **CoWeSe Baseline (`0` Synthetic)**: Pass `data/cowese/cowese_prepared.csv` directly to `scripts/pretraining_mlm.py`.
- **Real Seeds Control (`29,812` authentic seeds + `251,548` CoWeSe, Appendix B)**:
  ```bash
  python scripts/build_corpus_real_seeds.py \
    --input-dir corpus/por_source \
    --output corpus_gigante/maestro_real_seeds.csv

  python scripts/mix_corpus.py \
    --synthetic corpus_gigante/maestro_real_seeds.csv \
    --external data/cowese/cowese_prepared.csv \
    --output corpus_gigante/corpus_train_real_seeds.csv \
    --seed 42
  ```

---

## Step 2.5 — Strict Zero-Leakage Decontamination & Verification Gate (v3)

To guarantee `0.0%` leakage from generation seeds, in-context RAG exemplars, synthetic outputs, and `CoWeSe` into any downstream test target, run `scripts/decontaminate_v3_strict.py` followed by the mandatory verification gate `scripts/verify_v3_zero_leakage.py`:

```bash
# 1. Normalize (NFKD accent-free, __Mask__-free), deduplicate cross-corpus copies,
#    and purge all 9 benchmark test targets (100% of CARMEN-I & ACHS + official test splits)
python scripts/decontaminate_v3_strict.py \
  --carmen-dir ~/datasets/carmen/CARMEN-I/ann/masked/ner \
  --achs-dir ~/datasets/achs/masked_achs-privacy_corpus \
  --cowese-csv data/cowese/cowese_prepared.csv \
  --report-out results/v3_audit/decontam_v3_report.json

# 2. Hard gate: independently scans all 4 clean master CSVs against all 9 benchmarks (assert TOTAL_LEAKS == 0)
python scripts/verify_v3_zero_leakage.py \
  --carmen-dir ~/datasets/carmen/CARMEN-I/ann/masked/ner \
  --achs-dir ~/datasets/achs/masked_achs-privacy_corpus
```

After NFKD normalized deduplication (`825` `<15`-word entries and `2,646` cross-corpus copies across `ClinText-SP` removed) and test/ACHS exclusion (`4,645` overlapping seed entries removed), strict cleaning yields:

| Source (`corpus/por_source/`) | Raw | `<15w` | Norm. Cross-Corpus Dup | Test/ACHS Excluded | Clean Real Seeds | Clean Synth 27B (`N=10`) | Clean Synth 8B (`N=10`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `livingner` | `13,443` | `0` | `1,385` | `1,555` | `10,503` | `82,453` | `81,407` |
| `chilean_waiting_list` | `8,991` | `800` | `15` | `0` | `8,176` | `74,248` | `79,289` |
| `achs_pseudo` | `2,841` | `25` | `0` | `717` | `2,099` | `15,452` | `13,961` |
| `cares` | `3,219` | `0` | `2` | `1,183` | `2,034` | `5,512` | `3,712` |
| `cantemist` | `1,298` | `0` | `0` | `383` | `915` | `3,074` | `3,128` |
| `e3c` | `504` | `0` | `0` | `3` | `501` | `4,922` | `4,901` |
| `jart` | `519` | `0` | `0` | `32` | `487` | `4,025` | `4,048` |
| `cardioccc` | `508` | `0` | `0` | `65` | `443` | `2,896` | `2,789` |
| `reccmi` | `376` | `0` | `0` | `9` | `367` | `3,291` | `3,270` |
| `meddoplace` | `1,000` | `0` | `806` | `136` | `58` | `5,537` | `5,521` |
| `adolescere` | `49` | `0` | `0` | `0` | `49` | `485` | `490` |
| `atadolcc` | `48` | `0` | `0` | `0` | `48` | `478` | `480` |
| `spaccc` | `1,000` | `0` | `438` | `562` | `0` | `310` | `310` |
| **Total Clean Clinical** | **`33,796`** | **`825`** | **`2,646`** | **`4,645`** | **`25,680`** | **`202,683`** *(`N=5`: 106,670; `N=1`: 21,845)* | **`203,306`** *(`N=5`: 105,257; `N=1`: 21,523)* |

Scrubbed `CoWeSe` retains `251,510` documents (`7` leaked documents and `31` normalized duplicates removed), with **`TOTAL_LEAKS = 0`** verified across all four clean master corpora and all nine benchmarks.

---

## Step 3 — Continual Pre-Training (MLM) & Compute Matching

Compute the exact number of epochs needed so the `Real Seeds` control matches the optimizer step budget of `Flagship 27B (N=10)` (`454,193` total documents with clean `CoWeSe` $\rightarrow$ `66,378` optimizer steps across `3.0` epochs; `Real Seeds` `277,190` documents $\rightarrow$ **`4.454` epochs**):

```bash
python experiments/match_compute.py \
  --target-corpus runs/v3_clean/train_27b_n10_cowese.csv \
  --control-corpus runs/v3_clean/train_real_seeds_cowese.csv \
  --target-epochs 3.0 --batch-size 32 --world-size 1 \
  --out results/v3_audit/compute_matching_v3.json
```

Continually pre-train `FacebookAI/xlm-roberta-large` for 3.0 full epochs (or `4.454` epochs for the compute-matched `Real Seeds` control) with sliding-window chunking (`max_seq_length = 512`, `stride = 128`), dynamic 15% MLM masking, `lr = 2e-5`, `batch_size = 32`, `weight_decay = 0.1`, `warmup_ratio = 0.1`, `val_split = 0.05`, and BF16 precision:

```bash
python scripts/pretraining_mlm.py \
  --corpus corpus_gigante/corpus_train_27b_n10_cowese.csv \
  --output_dir runs/clinical-synth-27b-n10 \
  --model_base FacebookAI/xlm-roberta-large \
  --epochs 3.0 \
  --batch_size 32 \
  --lr 2e-5 \
  --weight_decay 0.1 \
  --warmup_ratio 0.1 \
  --val_split 0.05 \
  --max_seq_length 512 \
  --stride 128 \
  --mlm-probability 0.15 \
  --bf16 \
  --seed 42
```

For multi-GPU DDP training, launch `scripts/pretraining_mlm.py` with `torchrun --nproc_per_node=N`.

---

## Step 4 — Downstream Fine-Tuning & Evaluation

Run all 9 downstream benchmarks with a single command (automatically skipping `ACHS` / `CARMEN-I` if not locally present):

```bash
bash scripts/eval_suite.sh runs/clinical-synth-27b-n10/final results/results_master_benchmark.csv
```

Or run each block individually:

### 4.1 Corrected Word-Level 5-Fold Clinical NER Benchmarks (`CARMEN-I`, `ACHS`)

For strictly leak-free target evaluation without tokenizer-dependent F1 differences, CRLF offset drift, or 512-token truncation, run `experiments/ner_eval_v2.py` across the stratified 5-fold splits (`configs/splits/carmen_i__5fold.json` and `configs/splits/achs__5fold.json`):

```bash
for FOLD in 0 1 2 3 4; do
  python experiments/ner_eval_v2.py \
    --base-model runs/v3_clean/flagship-27b-n10/final \
    --brat-dir ~/datasets/carmen/CARMEN-I/ann/masked/ner \
    --dataset-name carmen_i \
    --fold-file configs/splits/carmen_i__5fold.json \
    --fold ${FOLD} --seed 42 --epochs 15 --batch-size 16 \
    --learning-rate 2e-5 --weight-decay 0.01 \
    --max-length 512 --stride 128 \
    --results-csv results/v3/ner_carmen_achs_5fold.csv \
    --perdoc-dir results/v3/perdoc
done
```

Compute paired *t*-tests with Holm-Bonferroni correction and paired document-level bootstrap confidence intervals (`5,000` resamples) via `experiments/stats_v2.py`:

```bash
python experiments/stats_v2.py \
  --results-csv results/v3/ner_carmen_achs_5fold.csv \
  --target runs/v3_clean/flagship-27b-n10/final \
  --baselines FacebookAI/xlm-roberta-large IIC/RigoBERTa-Clinical llange/xlm-roberta-large-spanish-clinical runs/v3_clean/real-seeds-matched/final \
  --out-dir results/v3/stats
```

> *(Legacy fixed-split multi-seed runner `scripts/finetune_eval.py` is retained for single-seed ablations and 10%/25%/50%/100% learning-curve baselines.)*

### 4.2 Public Biomedical NER Shared Tasks & Pretraining Exposure Notes

On the seven public shared tasks (`cantemist`, `livingner1`, `pharmaconer`, `meddocan`, `distemist`, `caresA`, `caresC`), models are evaluated strictly on the **fixed official `test` partition** (rather than 5-fold CV, because their official `train` splits belong to `ClinText-SP`). Clean `v3` encoders have `0.0%` test leakage across all seven benchmarks, whereas `CLIN-X-ES` had SciELO/MeSpEn source exposure on the five IberLEF NER collections (2022) and `RigoBERTa-Clinical` had `ClinText-SP` source exposure (2025).

```bash
python scripts/benchmark.py \
  --models runs/v3_clean/flagship-27b-n10/final FacebookAI/xlm-roberta-large IIC/RigoBERTa-Clinical \
  --datasets cantemist livingner1 pharmaconer meddocan distemist \
  --num-train-epochs 15 \
  --per-device-train-batch-size 16 \
  --per-device-eval-batch-size 16 \
  --learning-rate 2e-5 \
  --weight-decay 0.01 \
  --warmup-steps 100 \
  --seeds 42 123 2024 \
  --results-csv results/results_master_benchmark.csv
```

### 4.3 Clinical Sequence Classification (`CARES-A`, `CARES-C`)

```bash
python scripts/benchmark_cls.py \
  --models runs/clinical-synth-27b-n10/final FacebookAI/xlm-roberta-large IIC/RigoBERTa-Clinical \
  --datasets caresA caresC \
  --num-train-epochs 3 \
  --seeds 42 \
  --results-csv results/results_master_benchmark.csv
```

### 4.4 Low-Resource Sample Efficiency (`10%`, `25%`, `50%`, `100%`)

```bash
for FRAC in 0.10 0.25 0.50 1.00; do
  python scripts/finetune_eval.py \
    --base-model runs/clinical-synth-27b-n10/final \
    --dataset achs \
    --epochs 15 \
    --subsample-train-fraction ${FRAC} \
    --seed 42 \
    --results-csv results/results_sample_efficiency.csv
done
```

---

## Step 5 — Privacy, Diversity, Novelty & Blinded Clinical Evaluation (`Jev-1.13`)

### 5.1 Privacy, Verbatim Memorization & PII Audits

```bash
# Verbatim k-gram overlap & Longest Common Substring (LCS) vs real seeds (Table 5, Figs. 7-8)
python scripts/analyze_privacy_memorization.py

# Automated PII/PHI identifier leakage audit (Table 6; pass --dataset cantemist if ACHS is unavailable)
python scripts/audit_pii_leakage.py --dataset achs_pseudo
```

### 5.2 Corpus Lexical Diversity & Clinical Concept Expansion

*(Audit scripts in Steps 5.1–5.2 automatically handle single-generator runs when only `8B` or only `27B` outputs are available.)*

```bash
# Vocabulary size, average length, STTR-1000, Distinct-2/3, Hapax ratio,
# specialized clinical terms (affix morphology), medical density, and 3/4-gram novelty (Table 7, Fig. 4)
python scripts/analyze_corpus_diversity.py

# Intra-seed redundancy (Self-BLEU-4) & novel medical concepts across aligned seed clusters (Table 8, Fig. 9)
# Default --max-cases 3000 covers all 2,812 aligned ACHS clusters (pass --dataset cantemist if ACHS is unavailable)
python scripts/analyze_clinical_novelty.py --dataset achs_pseudo --max-cases 3000
```

### 5.3 Blinded Dual-Judge Clinical Quality Evaluation (`Jev-1.13` & `Mistral-Small-24B`)

Evaluates balanced synthetic clinical notes (`N=130` for 27B and `N=130` for 8B) alongside `N=120` authentic clinical reference notes across four 5-point criteria (*Clinical Plausibility*, *Professional Medical Register*, *Internal Consistency*, and *Document Completeness*) using both `TypeSafe Jev-1.13` and an independent external LLM judge (`mistralai/mistral-small-24b-instruct-2501`):

> **API Key Required:** Export `OPENROUTER_API_KEY` before running `run_jev_eval.py` or `experiments/jev_reference_and_second_judge.py`.

```bash
export OPENROUTER_API_KEY="your_openrouter_api_key"

# 1. Sample balanced clinical notes across available sources (seed=42)
python scripts/extract_geval_sample_5200.py --per-source 200

# 2. Run concurrent Jev-1.13 structured decision evaluation
python scripts/run_jev_eval.py \
  --input-file results/geval_sample_data_5200.json \
  --max-workers 16

# 3. Cross-check with authentic reference notes + second judge (Mistral-Small-24B)
python experiments/jev_reference_and_second_judge.py \
  --real-seeds-csv corpus_gigante/maestro_real_seeds__v3clean.csv \
  --jev-csv results/cheap/judges/jev_scores.csv
```

Additional synthetic-vs-seed and cross-pool 3-gram novelty / proper-name carryover checks are run via:

```bash
python experiments/audit_synthetic_overlap_v2.py
```

### 5.4 Statistical Significance & Main Figures

Compute two-tailed paired *t*-tests, Cohen's $d_z$, pooled Cohen's $d$, and Holm-Bonferroni corrections (Table 10 & Appendix B), and generate `figures/fig1_density_scaling.{pdf,png}`, `figures/fig2_head_to_head_baselines.{pdf,png}`, `figures/fig6_sample_efficiency_curve.{pdf,png}`, and `figures/significance_report.txt`:

```bash
# Using Step 4 output CSV (pass --target-model and optional --sample-efficiency-csv to evaluate your own model):
python scripts/analyze_significance_and_plots.py \
  --results-csv results/results_master_benchmark.csv \
  --target-model runs/clinical-synth-27b-n10/final

# Or reproduce directly from manuscript multi-seed tables:
python scripts/analyze_significance_and_plots.py --use-paper-results
```

---

## License

This code is released under the [MIT License](LICENSE). Third-party datasets (`IIC/ClinText-SP`, `PlanTL-GOB-ES`, `CoWeSe`, `CARMEN-I`, `ACHS`) and base/generator models (`FacebookAI/xlm-roberta-large`, `Qwen/Qwen3-8B`, `Qwen/Qwen3.8-27B`) remain subject to their respective licenses and data-use agreements.
