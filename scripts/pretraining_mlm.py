"""
CONTINUAL PRETRAINING — MLM sobre corpus sintético clínico
=============================================================
Replica la metodología de RigoBERTa Clinical (García Subies et al. 2025)
aplicada sobre xlm-roberta-large-spanish-clinical (Lange et al. 2021)
como modelo base — ver plan_pretraining.md para la justificación de
por qué este camino y no partir de RigoBERTa 2 directamente.

Metodología (de RigoBERTa Clinical, arxiv 2503.18594):
    - Objetivo: Masked Language Modeling (MLM)
    - Secuencias >512 tokens: segmentadas con stride 128
    - Batch size 32, LR 2e-5, AdamW, weight decay 0.1 (mejor config
      de su grid search — la usamos como punto de partida)
    - 2-3 épocas con early stopping según loss de validación

Requisitos:
    pip install transformers datasets accelerate torch --break-system-packages

Uso:
    python scripts/pretraining_mlm.py \
        --corpus corpus_gigante/maestro.csv \
        --output_dir modelos/clinical-synth-v1 \
        --epochs 3 \
        --batch_size 32

Para monitorear:
    Usa TensorBoard sobre output_dir/runs, o revisa el log de Trainer
    directamente en stdout (eval_loss cada eval_steps).
"""

import argparse
import logging
import os
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# CONFIGURACIÓN — basada en RigoBERTa Clinical (mejor config de su grid search)
# ─────────────────────────────────────────────────────────────────

MODEL_BASE      = "FacebookAI/xlm-roberta-large"
MAX_SEQ_LENGTH  = 512
STRIDE          = 128       # para segmentar textos >512 tokens, igual que RigoBERTa Clinical
MLM_PROBABILITY = 0.15      # estándar para MLM (BERT/RoBERTa), no especificado distinto en los papers
SEED            = 42

# Hiperparámetros — punto de partida directo de la config ganadora
# de RigoBERTa Clinical (batch 32, LR 2e-5, AdamW, wd 0.1)
DEFAULT_BATCH_SIZE    = 32
DEFAULT_LR            = 2e-5
DEFAULT_WEIGHT_DECAY  = 0.1
DEFAULT_EPOCHS        = 3
DEFAULT_WARMUP_RATIO  = 0.1   # no especificado explícitamente en el paper; valor estándar razonable
DEFAULT_VAL_SPLIT     = 0.05  # 5% held-out para loss de validación / early stopping


# ─────────────────────────────────────────────────────────────────
# CARGA Y PREPARACIÓN DEL CORPUS
# ─────────────────────────────────────────────────────────────────

def load_corpus(csv_path: str) -> list[str]:
    """
    Carga el maestro.csv reconstruido y devuelve la lista de textos.
    Espera columnas: text, source_source, corpus_origen
    (ver reconstruir_maestro.py).
    """
    df = pd.read_csv(csv_path)
    if "text" not in df.columns:
        raise ValueError(f"El CSV no tiene columna 'text'. Columnas encontradas: {list(df.columns)}")

    textos = df["text"].dropna().astype(str).tolist()
    textos = [t for t in textos if t.strip()]

    logger.info(f"Corpus cargado: {len(textos)} textos desde {csv_path}")
    return textos


def tokenize_and_chunk(textos: list[str], tokenizer, max_length: int, stride: int) -> Dataset:
    """
    Tokeniza y segmenta textos largos con stride, igual que RigoBERTa
    Clinical. Usa return_overflowing_tokens para que un texto de, por
    ejemplo, 1200 tokens se convierta en varios ejemplos de
    entrenamiento de 512 tokens con 128 de solapamiento, en vez de
    truncarlo y perder el resto.
    """
    dataset = Dataset.from_dict({"text": textos})

    def _tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            padding=False,  # el padding dinámico lo hace el collator, no acá
        )

    tokenized = dataset.map(
        _tokenize,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizando y segmentando (stride=128)",
    )

    # return_overflowing_tokens agrega una columna "overflow_to_sample_mapping"
    # que no necesitamos para el Trainer — la quitamos si está presente.
    if "overflow_to_sample_mapping" in tokenized.column_names:
        tokenized = tokenized.remove_columns(["overflow_to_sample_mapping"])

    logger.info(f"Tras tokenizar y segmentar: {len(tokenized)} ejemplos de entrenamiento")
    return tokenized


# ─────────────────────────────────────────────────────────────────
# ENTRENAMIENTO
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="Ruta al maestro.csv reconstruido")
    parser.add_argument("--output_dir", required=True, help="Carpeta donde guardar el modelo entrenado")
    parser.add_argument("--model_base", default=MODEL_BASE, help="Modelo base de HuggingFace")
    parser.add_argument("--epochs", type=float, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--warmup_ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    parser.add_argument("--val_split", type=float, default=DEFAULT_VAL_SPLIT)
    parser.add_argument("--val_corpus", default=None,
                        help="Optional pre-split validation CSV (prevents train/val leakage when training corpus is upsampled)")
    parser.add_argument("--max_seq_length", type=int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Subir si la VRAM no alcanza para batch_size completo de una")
    parser.add_argument("--fp16", action="store_true", default=False,
                        help="Forzar precisión FP16 (por defecto se auto-detecta BF16 si está soportado)")
    parser.add_argument("--bf16", action="store_true", default=False,
                        help="Forzar precisión BF16 (óptimo para NVIDIA H100/A100)")
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--stride", type=int, default=STRIDE,
                        help="Stride para segmentar textos largos (>max_seq_length)")
    parser.add_argument("--mlm-probability", type=float, default=MLM_PROBABILITY,
                        help="Probabilidad de masking para MLM")
    args = parser.parse_args()

    set_seed(args.seed)

    has_cuda = torch.cuda.is_available()
    bf16_supported = has_cuda and torch.cuda.is_bf16_supported()

    if args.bf16:
        use_bf16 = True
        use_fp16 = False
    elif args.fp16:
        use_bf16 = False
        use_fp16 = has_cuda
    else:
        # Auto-selección: BF16 si está soportado por hardware (e.g. Hopper H100), sino FP16
        use_bf16 = bf16_supported
        use_fp16 = has_cuda and not use_bf16

    if not has_cuda:
        logger.warning("⚠ CUDA no disponible — esto va a correr en CPU y ser extremadamente lento")
    else:
        logger.info(f"GPUs disponibles: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        logger.info(f"Precisión seleccionada: bf16={use_bf16}, fp16={use_fp16}")

    # ── Cargar tokenizer y modelo base ──────────────────────────
    logger.info(f"Cargando modelo base: {args.model_base}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_base)
    model     = AutoModelForMaskedLM.from_pretrained(args.model_base)

    # ── Cargar y preparar corpus ─────────────────────────────────
    textos    = load_corpus(args.corpus)
    tokenized = tokenize_and_chunk(textos, tokenizer, args.max_seq_length, args.stride)

    # ── Split train/val ──────────────────────────────────────────
    if args.val_corpus:
        train_dataset = tokenized
        val_textos = load_corpus(args.val_corpus)
        eval_dataset = tokenize_and_chunk(val_textos, tokenizer, args.max_seq_length, args.stride)
        logger.info(f"Train: {len(train_dataset)} ejemplos | Val (external): {len(eval_dataset)} ejemplos")
    else:
        split = tokenized.train_test_split(test_size=args.val_split, seed=args.seed)
        train_dataset = split["train"]
        eval_dataset  = split["test"]
        logger.info(f"Train: {len(train_dataset)} ejemplos | Val: {len(eval_dataset)} ejemplos")

    # ── Data collator para MLM ───────────────────────────────────
    # Aplica el masking dinámicamente en cada batch (estándar de
    # HuggingFace para MLM) y hace el padding dinámico que dejamos
    # pendiente en la tokenización.
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=args.mlm_probability,
    )

    # Calcular warmup_steps (compatible con Transformers 5.x)
    total_steps = int((len(train_dataset) / (args.batch_size * max(args.gradient_accumulation_steps, 1))) * args.epochs)
    warmup_steps = max(int(total_steps * args.warmup_ratio), 50)
    logger.info(f"Total steps estimados: {total_steps} | Warmup steps: {warmup_steps}")

    # ── TrainingArguments ────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,
        optim="adamw_torch",  # AdamW, igual que RigoBERTa Clinical
        fp16=use_fp16,
        bf16=use_bf16,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,  # no acumular checkpoints indefinidamente
        logging_steps=args.logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["tensorboard"],
        seed=args.seed,
        dataloader_num_workers=4,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # ── Entrenar ──────────────────────────────────────────────────
    logger.info("Iniciando entrenamiento...")
    logger.info(f"  Modelo base:    {args.model_base}")
    logger.info(f"  Corpus:         {args.corpus} ({len(textos)} textos → {len(tokenized)} ejemplos)")
    logger.info(f"  Épocas:         {args.epochs}")
    logger.info(f"  Batch size:     {args.batch_size} (x{args.gradient_accumulation_steps} accum = "
                f"{args.batch_size * args.gradient_accumulation_steps} efectivo)")
    logger.info(f"  Learning rate:  {args.lr}")
    # Detectar si hay checkpoints previos para retomar automáticamente
    ckpts = sorted(
        Path(args.output_dir).glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0
    )
    if ckpts:
        logger.info(f"▶ Retomando entrenamiento automáticamente desde checkpoint previo: {ckpts[-1]}")
        trainer.train(resume_from_checkpoint=str(ckpts[-1]))
    else:
        logger.info("▶ Iniciando entrenamiento desde el principio")
        trainer.train()

    # ── Guardar modelo final ─────────────────────────────────────
    final_path = Path(args.output_dir) / "final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    logger.info(f"✓ Modelo final guardado en: {final_path}")

    # ── Reporte final ─────────────────────────────────────────────
    metrics = trainer.evaluate()
    logger.info(f"Métricas finales de validación: {metrics}")


if __name__ == "__main__":
    main()