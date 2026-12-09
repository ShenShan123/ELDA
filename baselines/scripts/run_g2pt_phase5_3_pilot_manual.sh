#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
G2PT_DIR="$ROOT/g2pt"
PHASE_DIR="$ROOT/results/g2pt/phase5_3_pilot"
PREPARED_DIR="$PHASE_DIR/prepared_inputs"
TOKENIZER_DIR="$G2PT_DIR/tokenizers/gc_full_pilot"
PY="/path/to/conda/envs/g2pt_env/bin/python"

TRAIN_GRAPHS=5000
VAL_GRAPHS=512
TEST_GRAPHS=512
MAX_EPOCHS=5
BATCH_SIZE=4
MAX_ITERS=$((TRAIN_GRAPHS / BATCH_SIZE * MAX_EPOCHS))
GENERATED_SAMPLES=512
SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-6144}"

mkdir -p "$PHASE_DIR/checkpoints" "$PHASE_DIR/raw_outputs" "$PHASE_DIR/decoded_graphs" "$PHASE_DIR/eval_inputs" "$PHASE_DIR/logs" "$PHASE_DIR/reports"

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
export G2PT_GC_FULL_PILOT_DIR="$PREPARED_DIR"

{
echo "===== G2PT Phase 5.3 pilot manual run ====="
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
else:
    raise SystemExit(42)
PY
nvidia-smi

echo "===== build pilot tokenizer ====="
"$PY" "$ROOT/eval_bridge/g2pt/build_gc_full_tiny_tokenizer.py" \
  --dataset-name gc_full_pilot \
  --prepared-dir "$PREPARED_DIR" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --model-max-length 6144

echo "===== pilot train ====="
cd "$G2PT_DIR"
"$PY" train.py \
  configs/networks/small.py \
  configs/datasets/gc_full_pilot.py \
  --out_dir="$PHASE_DIR/checkpoints" \
  --wandb_log=False \
  --always_save_checkpoint=True \
  --gradient_accumulation_steps=1 \
  --batch_size="$BATCH_SIZE" \
  --block_size=6144 \
  --vocab_size=421 \
  --eval_interval=625 \
  --eval_iters=16 \
  --log_interval=25 \
  --max_iters="$MAX_ITERS" \
  --warmup_iters=100 \
  --lr_decay_iters="$MAX_ITERS" \
  --compile=False \
  --device=cuda

echo "===== pilot sample ====="
if [ "$SAMPLE_MAX_LENGTH" -lt 5003 ]; then
  echo "warning=sample_max_length_below_p99_training_sequence_length"
  echo "pilot_p99_sequence_length=5003"
  echo "sample_max_length=$SAMPLE_MAX_LENGTH"
fi
"$PY" sample.py \
  --out_dir "$PHASE_DIR/checkpoints" \
  --tokenizer_path "$TOKENIZER_DIR" \
  --batch_size 16 \
  --num_samples "$GENERATED_SAMPLES" \
  --seed 1337 \
  --max_length "$SAMPLE_MAX_LENGTH" \
  --device cuda

test -s "$PHASE_DIR/checkpoints/generated_sequences.txt"
cp -f "$PHASE_DIR/checkpoints/generated_sequences.txt" "$PHASE_DIR/raw_outputs/generated_sequences.txt"
if [ -f "$PHASE_DIR/checkpoints/generated_graphs.pkl" ]; then
  cp -f "$PHASE_DIR/checkpoints/generated_graphs.pkl" "$PHASE_DIR/raw_outputs/generated_graphs.pkl"
fi

echo "===== pilot tolerant decode ====="
"$PY" "$ROOT/eval_bridge/g2pt/decode_g2pt_sequences_to_graphs.py" \
  --sequences "$PHASE_DIR/checkpoints/generated_sequences.txt" \
  --out-dir "$PHASE_DIR/decoded_graphs" \
  --min-edges 1
cp -f "$PHASE_DIR/decoded_graphs/decode_report.json" "$PHASE_DIR/graph_decode_report.json"

echo "===== pilot eval adapter ====="
"$PY" "$ROOT/eval_bridge/g2pt/convert_g2pt_output_to_eval_format.py" \
  --raw-dir "$PHASE_DIR/raw_outputs" \
  --decoded-graph-dir "$PHASE_DIR/decoded_graphs" \
  --out-csv "$PHASE_DIR/eval_inputs/phase5_3_eval_records.csv" \
  --generation-mode phase5_3_pilot

echo "===== pilot metrics ====="
"$PY" "$ROOT/eval_bridge/g2pt/compute_phase5_3_metrics.py" \
  --phase-dir "$PHASE_DIR" \
  --prepared-dir "$PREPARED_DIR" \
  --eval-csv "$PHASE_DIR/eval_inputs/phase5_3_eval_records.csv" \
  --decoded-dir "$PHASE_DIR/decoded_graphs" \
  --train-graphs "$TRAIN_GRAPHS" \
  --val-graphs "$VAL_GRAPHS" \
  --test-graphs "$TEST_GRAPHS"

"$PY" - <<PY
import json
from pathlib import Path
phase = Path("$PHASE_DIR")
summary = {
    "train_graphs": $TRAIN_GRAPHS,
    "val_graphs": $VAL_GRAPHS,
    "epochs": $MAX_EPOCHS,
    "completed_steps": $MAX_ITERS,
    "final_train_loss": None,
    "final_val_loss": None,
    "device": "cuda",
    "checkpoint_path": str(phase / "checkpoints/ckpt.pt"),
    "status": "completed_manual_pilot_training"
}
log = phase / "logs/train.log"
if log.exists():
    for line in log.read_text(errors="ignore").splitlines():
        if line.startswith("step ") and "train loss" in line and "val loss" in line:
            parts = line.replace(",", "").split()
            summary["completed_steps"] = int(parts[1].rstrip(":"))
            summary["final_train_loss"] = float(parts[4])
            summary["final_val_loss"] = float(parts[7])
(phase / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\\n")
PY

echo "status=phase5_3_pilot_manual_completed"
echo "train_graphs=$TRAIN_GRAPHS"
echo "val_graphs=$VAL_GRAPHS"
echo "test_graphs=$TEST_GRAPHS"
echo "max_epochs=$MAX_EPOCHS"
echo "generated_samples=$GENERATED_SAMPLES"
} 2>&1 | tee "$PHASE_DIR/logs/train.log"
