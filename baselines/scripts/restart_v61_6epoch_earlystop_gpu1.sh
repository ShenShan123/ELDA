#!/usr/bin/env bash
set -euo pipefail

AUTOGRAPH=/path/to/ELDA
PY=/path/to/conda/envs/autograph/bin/python
OLD_RUN="$AUTOGRAPH/logs/train/CIRCUIT_SOURCE_NET_V61_4epoch_scratch_adaptive_gc_bs1/llama-s/0/runs/2026-06-30_15-30-23"
BEST="$OLD_RUN/llama-s.ckpt"
PREFIX=logs/train/CIRCUIT_SOURCE_NET_V61_6epoch_earlystop_continuation_restart2/llama-s/0
LOG="$AUTOGRAPH/logs/train/CIRCUIT_SOURCE_NET_V61_6epoch_earlystop_continuation_restart2.log"

export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

cd "$AUTOGRAPH"
exec "$PY" train.py \
  experiment=circuit_source_net_v61_clean_compact_load \
  final_test_num_samples=0 \
  model.gradient_checkpointing=false \
  train.adaptive_gradient_checkpointing=true \
  train.adaptive_gradient_checkpointing_threshold=16384 \
  datamodule.batch_size=1 \
  datamodule.num_workers=0 \
  trainer.accumulate_grad_batches=8 \
  trainer.devices=1 \
  trainer.strategy=auto \
  trainer.max_steps=42798 \
  +trainer.max_epochs=2 \
  trainer.val_check_interval=1.0 \
  trainer.check_val_every_n_epoch=1 \
  trainer.limit_val_batches=1.0 \
  train.optimizer.lr=0.00006 \
  train.initialize_from_checkpoint="$BEST" \
  train.resume_from_checkpoint=null \
  train.periodic_checkpoint_steps=500 \
  +train.early_stopping_patience=0 \
  +train.early_stopping_min_delta=0.0001 \
  +train.early_stopping_initial_best=0.03030824102461338 \
  logs.prefix="$PREFIX" \
  >> "$LOG" 2>&1
