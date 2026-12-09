#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/eda_synthesis_baselines
G2PT="$ROOT/g2pt"
OUT="$ROOT/results/g2pt/phase6_full_labeled_e25_v2"
PREPARED="$OUT/prepared_inputs"
TOKENIZER="$G2PT/tokenizers/gc_full_full_labeled"
PY=/path/to/conda/envs/g2pt_env/bin/python

TRAIN_GRAPHS=173700
VAL_GRAPHS=10054
TEST_GRAPHS=11681
MAX_EPOCHS="${MAX_EPOCHS:-25}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_ITERS="${MAX_ITERS:-$((TRAIN_GRAPHS / BATCH_SIZE * MAX_EPOCHS))}"
GENERATED_SAMPLES="${GENERATED_SAMPLES:-1024}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-16}"
SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-6144}"
EVAL_INTERVAL="${EVAL_INTERVAL:-5000}"
EVAL_ITERS="${EVAL_ITERS:-32}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
WARMUP_ITERS="${WARMUP_ITERS:-1000}"

export CUDA_VISIBLE_DEVICES="${G2PT_CUDA_VISIBLE_DEVICES:-1}"
export PYTHONUNBUFFERED=1
export G2PT_GC_FULL_FULL_LABELED_DIR="$PREPARED"

mkdir -p \
  "$OUT/checkpoints" "$OUT/raw_outputs" "$OUT/decoded_graphs" \
  "$OUT/eval_inputs" "$OUT/logs" "$PREPARED"

"$PY" "$ROOT/eval_bridge/g2pt/prepare_g2pt_labeled_input.py" \
  --out-dir "$PREPARED" \
  --train-limit "$TRAIN_GRAPHS" \
  --val-limit "$VAL_GRAPHS" \
  --test-limit "$TEST_GRAPHS"

"$PY" "$ROOT/eval_bridge/g2pt/build_gc_full_tiny_tokenizer.py" \
  --prepared-dir "$PREPARED" \
  --tokenizer-dir "$TOKENIZER" \
  --model-max-length 6144 \
  --dataset-name gc_full_full_labeled

VOCAB_SIZE="$("$PY" -c \
  "from transformers import AutoTokenizer; print(len(AutoTokenizer.from_pretrained('$TOKENIZER')))")"

INIT_FROM=scratch
if [[ -s "$OUT/checkpoints/ckpt.pt" ]]; then
  INIT_FROM=resume
fi

{
  echo "variant=G2PT-labeled-original-x"
  echo "train/val/test=$TRAIN_GRAPHS/$VAL_GRAPHS/$TEST_GRAPHS"
  echo "epochs=$MAX_EPOCHS batch_size=$BATCH_SIZE max_iters=$MAX_ITERS"
  echo "block_size=6144 vocab_size=$VOCAB_SIZE"
  echo "node_type_source=original_x"
  echo "pin_identity=false source_load_identity=false source_net=false"

  cd "$G2PT"
  "$PY" train.py \
    configs/networks/small.py \
    configs/datasets/gc_full_full_labeled.py \
    --out_dir="$OUT/checkpoints" \
    --init_from="$INIT_FROM" \
    --wandb_log=False \
    --always_save_checkpoint=True \
    --gradient_accumulation_steps=1 \
    --batch_size="$BATCH_SIZE" \
    --block_size=6144 \
    --vocab_size="$VOCAB_SIZE" \
    --eval_interval="$EVAL_INTERVAL" \
    --eval_iters="$EVAL_ITERS" \
    --log_interval="$LOG_INTERVAL" \
    --max_iters="$MAX_ITERS" \
    --warmup_iters="$WARMUP_ITERS" \
    --lr_decay_iters="$MAX_ITERS" \
    --compile=False \
    --device=cuda

  "$PY" sample.py \
    --out_dir "$OUT/checkpoints" \
    --tokenizer_path "$TOKENIZER" \
    --batch_size "$SAMPLE_BATCH_SIZE" \
    --num_samples "$GENERATED_SAMPLES" \
    --seed 1337 \
    --max_length "$SAMPLE_MAX_LENGTH" \
    --device cuda

  cp -f "$OUT/checkpoints/generated_sequences.txt" \
    "$OUT/raw_outputs/generated_sequences.txt"

  "$PY" "$ROOT/eval_bridge/g2pt/decode_g2pt_sequences_to_graphs.py" \
    --sequences "$OUT/checkpoints/generated_sequences.txt" \
    --out-dir "$OUT/decoded_graphs" \
    --mapping /path/to/ELDA/mapping.txt \
    --min-edges 1

  "$PY" - <<PY
import json
from pathlib import Path
out = Path("$OUT")
report = json.loads((out / "decoded_graphs/decode_report.json").read_text())
summary = {
    "variant": "G2PT-labeled-original-x",
    "train_graphs": $TRAIN_GRAPHS,
    "val_graphs": $VAL_GRAPHS,
    "test_graphs": $TEST_GRAPHS,
    "epochs": $MAX_EPOCHS,
    "batch_size": $BATCH_SIZE,
    "max_iters": $MAX_ITERS,
    "block_size": 6144,
    "vocab_size": int("$VOCAB_SIZE"),
    "generated_samples": $GENERATED_SAMPLES,
    "node_type_preserved": True,
    "pin_identity_added": False,
    "source_load_identity_added": False,
    "decoded_graph_count": report["decoded_graph_count"],
}
(out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
} 2>&1 | tee "$OUT/logs/train.log"
