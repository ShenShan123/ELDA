#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
G2PT_DIR="$ROOT/g2pt"
PHASE_DIR="$ROOT/results/g2pt/phase6_full"
PREPARED_DIR="$PHASE_DIR/prepared_inputs"
TOKENIZER_DIR="$G2PT_DIR/tokenizers/gc_full_full"
PY="/path/to/conda/envs/g2pt_env/bin/python"

TRAIN_GRAPHS=173700
VAL_GRAPHS=10054
TEST_GRAPHS=11681
MAX_EPOCHS="${MAX_EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_ITERS="${MAX_ITERS:-$((TRAIN_GRAPHS / BATCH_SIZE * MAX_EPOCHS))}"
GENERATED_SAMPLES="${GENERATED_SAMPLES:-1024}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-16}"
SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-6144}"
EVAL_INTERVAL="${EVAL_INTERVAL:-5000}"
EVAL_ITERS="${EVAL_ITERS:-32}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
WARMUP_ITERS="${WARMUP_ITERS:-1000}"

mkdir -p \
  "$PHASE_DIR/checkpoints" \
  "$PHASE_DIR/raw_outputs" \
  "$PHASE_DIR/decoded_graphs" \
  "$PHASE_DIR/eval_inputs" \
  "$PHASE_DIR/logs" \
  "$PHASE_DIR/reports"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate g2pt_env
unset LD_LIBRARY_PATH

if [ -n "${G2PT_CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$G2PT_CUDA_VISIBLE_DEVICES"
else
  SELECTED_GPU=""
  for GPU_ID in $(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null); do
    if CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" -c 'import torch; assert torch.cuda.is_available(); torch.empty(1, device="cuda"); print(torch.cuda.get_device_name(0))' >/dev/null 2>&1; then
      SELECTED_GPU="$GPU_ID"
      break
    fi
  done
  if [ -z "$SELECTED_GPU" ]; then
    echo "error=no_cuda_device_passed_allocation_probe"
    echo "hint=set G2PT_CUDA_VISIBLE_DEVICES to a GPU id that can allocate CUDA tensors"
    exit 42
  fi
  export CUDA_VISIBLE_DEVICES="$SELECTED_GPU"
fi

export G2PT_GC_FULL_FULL_DIR="$PREPARED_DIR"
INIT_FROM="scratch"
if [ -s "$PHASE_DIR/checkpoints/ckpt.pt" ]; then
  INIT_FROM="resume"
fi

{
echo "===== G2PT Phase 6 full manual run ====="
date
echo "which python: $(which python)"
"$PY" - <<'PY'
import os, sys, torch
print("sys.executable:", sys.executable)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch.__version__:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.cuda.device_count():", torch.cuda.device_count())
if torch.cuda.is_available():
    print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
    torch.empty(1, device="cuda")
    print("cuda allocation probe: ok")
else:
    raise SystemExit(42)
PY
nvidia-smi

echo "===== phase6 config ====="
echo "train_graphs=$TRAIN_GRAPHS"
echo "val_graphs=$VAL_GRAPHS"
echo "test_graphs=$TEST_GRAPHS"
echo "max_epochs=$MAX_EPOCHS"
echo "batch_size=$BATCH_SIZE"
echo "max_iters=$MAX_ITERS"
echo "generated_samples=$GENERATED_SAMPLES"
echo "sample_max_length=$SAMPLE_MAX_LENGTH"
echo "init_from=$INIT_FROM"

echo "===== full train ====="
cd "$G2PT_DIR"
"$PY" train.py \
  configs/networks/small.py \
  configs/datasets/gc_full_full.py \
  --out_dir="$PHASE_DIR/checkpoints" \
  --init_from="$INIT_FROM" \
  --wandb_log=False \
  --always_save_checkpoint=True \
  --gradient_accumulation_steps=1 \
  --batch_size="$BATCH_SIZE" \
  --block_size=6144 \
  --vocab_size=514 \
  --eval_interval="$EVAL_INTERVAL" \
  --eval_iters="$EVAL_ITERS" \
  --log_interval="$LOG_INTERVAL" \
  --max_iters="$MAX_ITERS" \
  --warmup_iters="$WARMUP_ITERS" \
  --lr_decay_iters="$MAX_ITERS" \
  --compile=False \
  --device=cuda

echo "===== full sample ====="
"$PY" sample.py \
  --out_dir "$PHASE_DIR/checkpoints" \
  --tokenizer_path "$TOKENIZER_DIR" \
  --batch_size "$SAMPLE_BATCH_SIZE" \
  --num_samples "$GENERATED_SAMPLES" \
  --seed 1337 \
  --max_length "$SAMPLE_MAX_LENGTH" \
  --device cuda

test -s "$PHASE_DIR/checkpoints/generated_sequences.txt"
cp -f "$PHASE_DIR/checkpoints/generated_sequences.txt" "$PHASE_DIR/raw_outputs/generated_sequences.txt"
if [ -f "$PHASE_DIR/checkpoints/generated_graphs.pkl" ]; then
  cp -f "$PHASE_DIR/checkpoints/generated_graphs.pkl" "$PHASE_DIR/raw_outputs/generated_graphs.pkl"
fi

echo "===== full tolerant decode ====="
"$PY" "$ROOT/eval_bridge/g2pt/decode_g2pt_sequences_to_graphs.py" \
  --sequences "$PHASE_DIR/checkpoints/generated_sequences.txt" \
  --out-dir "$PHASE_DIR/decoded_graphs" \
  --min-edges 1
cp -f "$PHASE_DIR/decoded_graphs/decode_report.json" "$PHASE_DIR/graph_decode_report.json"

echo "===== full eval adapter ====="
"$PY" "$ROOT/eval_bridge/g2pt/convert_g2pt_output_to_eval_format.py" \
  --raw-dir "$PHASE_DIR/raw_outputs" \
  --decoded-graph-dir "$PHASE_DIR/decoded_graphs" \
  --out-csv "$PHASE_DIR/eval_inputs/phase6_eval_records.csv" \
  --generation-mode phase6_full

echo "===== full metrics ====="
"$PY" "$ROOT/eval_bridge/g2pt/compute_g2pt_phase_metrics.py" \
  --phase-name phase6_full \
  --phase-dir "$PHASE_DIR" \
  --prepared-dir "$PREPARED_DIR" \
  --eval-csv "$PHASE_DIR/eval_inputs/phase6_eval_records.csv" \
  --decoded-dir "$PHASE_DIR/decoded_graphs" \
  --train-graphs "$TRAIN_GRAPHS" \
  --val-graphs "$VAL_GRAPHS" \
  --test-graphs "$TEST_GRAPHS" \
  --generated-target "$GENERATED_SAMPLES"

"$PY" - <<PY
import json
from pathlib import Path
phase = Path("$PHASE_DIR")
summary = {
    "train_graphs": $TRAIN_GRAPHS,
    "val_graphs": $VAL_GRAPHS,
    "test_graphs": $TEST_GRAPHS,
    "epochs": int("$MAX_EPOCHS"),
    "max_iters": int("$MAX_ITERS"),
    "batch_size": int("$BATCH_SIZE"),
    "generated_samples": int("$GENERATED_SAMPLES"),
    "sample_max_length": int("$SAMPLE_MAX_LENGTH"),
    "checkpoint_path": str(phase / "checkpoints/ckpt.pt"),
    "status": "completed_manual_full_training",
}
(phase / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\\n")
PY

echo "status=phase6_full_manual_completed"
echo "generated_samples=$GENERATED_SAMPLES"
echo "sample_max_length=$SAMPLE_MAX_LENGTH"
} 2>&1 | tee "$PHASE_DIR/logs/train.log"
