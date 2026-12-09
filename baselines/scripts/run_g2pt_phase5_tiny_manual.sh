#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
G2PT_DIR="$ROOT/g2pt"
PREPARED_DIR="$ROOT/results/g2pt/phase5_tiny/prepared_inputs"
OUT="$ROOT/results/g2pt/phase5_2_tiny"
TOKENIZER_DIR="$G2PT_DIR/tokenizers/gc_full_tiny"
PY="/path/to/conda/envs/g2pt_env/bin/python"

TRAIN_GRAPHS=512
VAL_GRAPHS=128
MAX_EPOCHS=2
BATCH_SIZE=2
MAX_ITERS=$((TRAIN_GRAPHS / BATCH_SIZE * MAX_EPOCHS))
GENERATED_SAMPLES=128

mkdir -p "$OUT/raw_outputs" "$OUT/eval_inputs" "$OUT/checkpoints"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate g2pt_env
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export G2PT_GC_FULL_TINY_DIR="$PREPARED_DIR"

{
echo "===== G2PT Phase 5.2 tiny manual run ====="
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

echo "===== build tokenizer ====="
"$PY" "$ROOT/eval_bridge/g2pt/build_gc_full_tiny_tokenizer.py" \
  --prepared-dir "$PREPARED_DIR" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --model-max-length 6144

echo "===== tiny train ====="
cd "$G2PT_DIR"
"$PY" train.py \
  configs/networks/small.py \
  configs/datasets/gc_full_tiny.py \
  --out_dir="$OUT/checkpoints" \
  --wandb_log=False \
  --always_save_checkpoint=True \
  --gradient_accumulation_steps=1 \
  --batch_size="$BATCH_SIZE" \
  --block_size=6144 \
  --vocab_size=387 \
  --eval_interval=256 \
  --eval_iters=8 \
  --log_interval=8 \
  --max_iters="$MAX_ITERS" \
  --warmup_iters=16 \
  --lr_decay_iters="$MAX_ITERS" \
  --compile=False \
  --device=cuda

echo "===== tiny sample ====="
"$PY" sample.py \
  --out_dir "$OUT/checkpoints" \
  --tokenizer_path "$TOKENIZER_DIR" \
  --batch_size 16 \
  --num_samples "$GENERATED_SAMPLES" \
  --seed 1337

cp -f "$OUT/checkpoints/generated_sequences.txt" "$OUT/raw_outputs/generated_sequences.txt"
if [ -f "$OUT/checkpoints/generated_graphs.pkl" ]; then
  cp -f "$OUT/checkpoints/generated_graphs.pkl" "$OUT/raw_outputs/generated_graphs.pkl"
fi

"$PY" "$ROOT/eval_bridge/g2pt/convert_g2pt_output_to_eval_format.py" \
  --raw-dir "$OUT/raw_outputs" \
  --out-csv "$OUT/eval_inputs/phase5_2_eval_records.csv" \
  --generation-mode phase5_2_tiny_manual

echo "status=ready_manual_tiny_training_completed"
echo "train_graphs=$TRAIN_GRAPHS"
echo "val_graphs=$VAL_GRAPHS"
echo "max_epochs=$MAX_EPOCHS"
echo "generated_samples=$GENERATED_SAMPLES"
} 2>&1 | tee "$OUT/phase5_2_tiny_manual.log"
