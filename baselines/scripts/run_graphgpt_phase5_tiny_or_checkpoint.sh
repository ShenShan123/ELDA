#!/usr/bin/env bash
set -euo pipefail
ROOT="/path/to/eda_synthesis_baselines"
OUT="$ROOT/results/graphgpt/phase5_tiny"
mkdir -p "$OUT/raw_outputs" "$OUT/eval_inputs"
cd "$ROOT/graphgpt"
{
echo "===== GraphGPT Phase 5 tiny/checkpoint smoke ====="
date
echo "Prepared dataset-backed sequences are under $OUT/prepared_inputs"
find . -maxdepth 5 -type f \( -iname '*ckpt*' -o -iname '*.pt' -o -iname '*.pth' \) | sort || true
echo "TODO: no local GC_FULL-compatible checkpoint and custom dataset training interface remains unmapped."
echo "status=training_interface_unclear_or_checkpoint_missing"
} 2>&1 | tee "$OUT/phase5_train_or_sample.log"
