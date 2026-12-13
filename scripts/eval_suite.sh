#!/bin/bash
# Full downstream benchmark evaluation suite (v3_clean protocol, 9 datasets)
# - Block 1: Word-level 5-fold CV (experiments/ner_eval_v2.py) on CARMEN-I & ACHS -> ${OUT_DIR}/ner_5fold.csv
#   (automatically skips restricted local BRAT datasets if not present)
# - Block 2: 7 public Hugging Face benchmarks (benchmark.py + benchmark_cls.py) -> ${OUT_DIR}/public_benchmarks.csv
#   defaults to 3 seeds ("42 123 2024"; override with SEEDS="42" env var)

set -euo pipefail

MODEL=${1:?Usage: $0 <model_path_or_hf_id> [out_dir]}
OUT_DIR=${2:-results/v3}
SEEDS=${SEEDS:-"42 123 2024"}

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"

NER_CSV="${OUT_DIR}/ner_5fold.csv"
PUB_CSV="${OUT_DIR}/public_benchmarks.csv"
PERDOC_DIR="${OUT_DIR}/perdoc"
CKPT_ROOT="${OUT_DIR}/tmp_ckpt"

mkdir -p "$OUT_DIR" "$PERDOC_DIR" "$CKPT_ROOT"

echo "=========================================================================="
echo "FULL DOWNSTREAM BENCHMARK SUITE (v3_clean PROTOCOL, 9 DATASETS)"
echo "Model:      $MODEL"
echo "Out Dir:    $OUT_DIR"
echo "PublicSeeds:$SEEDS"
echo "=========================================================================="

is_done_ner() {
    local ds="$1"
    local fold="$2"
    [ -f "$NER_CSV" ] || return 1
    python3 - "$NER_CSV" "$MODEL" "$ds" "$fold" <<'PYEOF'
import csv, sys

csv_path, target_model, target_ds, target_fold = sys.argv[1:5]
with open(csv_path, "r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        if (
            row.get("model") == target_model
            and row.get("dataset") == target_ds
            and str(row.get("fold", "")).strip() == target_fold
            and str(row.get("seed", "")).strip() == "42"
            and str(row.get("train_fraction", "1.00")).strip() in ("", "1.00", "1.0", "1")
        ):
            sys.exit(0)
sys.exit(1)
PYEOF
}

is_done_pub() {
    local ds="$1"
    local seed="$2"
    [ -f "$PUB_CSV" ] || return 1
    python3 - "$PUB_CSV" "$MODEL" "$ds" "$seed" <<'PYEOF'
import csv, sys

csv_path, target_model, target_ds, target_seed = sys.argv[1:5]
with open(csv_path, "r", encoding="utf-8", newline="") as f:
    for r in csv.reader(f):
        if not r or r[0] == "timestamp":
            continue
        model = r[1]
        ds = r[2]
        seed = r[7].strip() if len(r) == 8 else (r[13].strip() if len(r) == 15 else "")
        if model == target_model and ds == target_ds and seed == target_seed:
            sys.exit(0)
sys.exit(1)
PYEOF
}

# 1. Target Clinical BRAT NER Benchmarks (5-fold word-level CV, 15 epochs, seed 42)
ACHS_DIR="$HOME/datasets/achs/masked_achs-privacy_corpus"
CARMEN_DIR="$HOME/datasets/carmen/CARMEN-I/ann/masked/ner"
ACHS_FOLD="configs/splits/achs__5fold.json"
CARMEN_FOLD="configs/splits/carmen_i__5fold.json"

echo "[1/3] Target clinical BRAT NER benchmarks (5-fold word-level CV)..."
for FOLD in 0 1 2 3 4; do
    if [ -d "$CARMEN_DIR" ]; then
        if is_done_ner "carmen_i" "$FOLD"; then
            echo "  [SKIP] CARMEN-I (Fold $FOLD) already logged."
        else
            python3 experiments/ner_eval_v2.py \
                --base-model "$MODEL" \
                --brat-dir "$CARMEN_DIR" \
                --dataset-name carmen_i \
                --fold-file "$CARMEN_FOLD" \
                --fold "$FOLD" \
                --seed 42 \
                --epochs 15 \
                --batch-size 16 \
                --learning-rate 2e-5 \
                --weight-decay 0.01 \
                --warmup-ratio 0.1 \
                --max-length 512 \
                --stride 128 \
                --output-dir "$CKPT_ROOT/ner_v2" \
                --results-csv "$NER_CSV" \
                --perdoc-dir "$PERDOC_DIR"
        fi
    elif [ "$FOLD" -eq 0 ]; then
        echo "  [SKIP] CARMEN-I directory not found at $CARMEN_DIR; skipping restricted benchmark."
    fi

    if [ -d "$ACHS_DIR" ]; then
        if is_done_ner "achs" "$FOLD"; then
            echo "  [SKIP] ACHS (Fold $FOLD) already logged."
        else
            python3 experiments/ner_eval_v2.py \
                --base-model "$MODEL" \
                --brat-dir "$ACHS_DIR" \
                --dataset-name achs \
                --fold-file "$ACHS_FOLD" \
                --fold "$FOLD" \
                --seed 42 \
                --epochs 15 \
                --batch-size 16 \
                --learning-rate 2e-5 \
                --weight-decay 0.01 \
                --warmup-ratio 0.1 \
                --max-length 512 \
                --stride 128 \
                --output-dir "$CKPT_ROOT/ner_v2" \
                --results-csv "$NER_CSV" \
                --perdoc-dir "$PERDOC_DIR"
        fi
    elif [ "$FOLD" -eq 0 ]; then
        echo "  [SKIP] ACHS directory not found at $ACHS_DIR; skipping restricted benchmark."
    fi
done

# 2. Public Hugging Face NER Shared Tasks (15 epochs)
echo "[2/3] Public biomedical NER shared tasks (CANTEMIST, LivingNER1, PharmaCoNER, MedDoCan, DisTEMIST)..."
read -r -a SEED_ARR <<< "$SEEDS"
for SEED in "${SEED_ARR[@]}"; do
    NER_PENDING=()
    for ds in cantemist livingner1 pharmaconer meddocan distemist; do
        if is_done_pub "$ds" "$SEED"; then
            echo "  [SKIP] $ds (Seed $SEED) already logged."
        else
            NER_PENDING+=("$ds")
        fi
    done
    if [ ${#NER_PENDING[@]} -gt 0 ]; then
        python3 scripts/benchmark.py \
            --models "$MODEL" \
            --datasets "${NER_PENDING[@]}" \
            --num-train-epochs 15 \
            --per-device-train-batch-size 16 \
            --per-device-eval-batch-size 16 \
            --learning-rate 2e-5 \
            --weight-decay 0.01 \
            --warmup-steps 100 \
            --seeds "$SEED" \
            --output-dir "$CKPT_ROOT/pub_ner" \
            --results-csv "$PUB_CSV"
    fi
done

# 3. Clinical Sequence Classification (3 epochs, Macro-F1)
echo "[3/3] Clinical classification benchmarks (CARES-A, CARES-C, Macro-F1)..."
for SEED in "${SEED_ARR[@]}"; do
    CLS_PENDING=()
    for ds in caresA caresC; do
        if is_done_pub "$ds" "$SEED"; then
            echo "  [SKIP] $ds (Seed $SEED) already logged."
        else
            CLS_PENDING+=("$ds")
        fi
    done
    if [ ${#CLS_PENDING[@]} -gt 0 ]; then
        python3 scripts/benchmark_cls.py \
            --models "$MODEL" \
            --datasets "${CLS_PENDING[@]}" \
            --num-train-epochs 3 \
            --seeds "$SEED" \
            --output-dir "$CKPT_ROOT/pub_cls" \
            --results-csv "$PUB_CSV"
    fi
done

rm -rf "$CKPT_ROOT"

echo "=========================================================================="
echo "[OK] Benchmark suite completed."
echo "  5-fold target NER CSV : $NER_CSV"
echo "  Public benchmarks CSV : $PUB_CSV"
echo "=========================================================================="
