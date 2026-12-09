#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
PHASE_DIR="$ROOT/results/graphgpt/phase6_recovery"
mkdir -p "$PHASE_DIR/logs" "$PHASE_DIR/reports"

{
echo "===== GraphGPT Phase 6 tiny manual status ====="
date
echo "status=blocked"
echo "blocker=training_interface_unclear_for_custom_gc_full_dataset_and_no_local_checkpoint"
echo "train_graphs=512"
echo "val_graphs=128"
echo "test_graphs=128"
echo "generated_samples=0"
echo "note=No training or sampling was launched because the custom GC_FULL dataset registry and checkpoint-compatible sampling path are not mapped."
} 2>&1 | tee "$PHASE_DIR/logs/tiny_manual_status.log"
