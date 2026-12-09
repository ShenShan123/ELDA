#!/usr/bin/env bash
set -euo pipefail

BASE=/path/to/eda_synthesis_baselines
AUTOGRAPH=/path/to/ELDA
PY=/path/to/conda/envs/autograph/bin/python
RUN=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_4epoch_scratch_adaptive_gc_bs1/llama-s/0/runs/2026-06-30_15-30-23
CKPT="$RUN/llama-s.ckpt"
CONFIG="$RUN/.hydra/config.yaml"
OUT="$BASE/results/source_net_v61/best4epoch_free_run_n1024"
SHARD="$OUT/shard_0000_1023"
MERGED="$OUT/merged"
METRICS="$OUT/metrics/v5_matched_view"
REFERENCE_CACHE="$BASE/results/source_net_v6_practical/phase3_raw_source_net_continuation_exhaustedclose_audit1024/metrics/v5_output_completed_1024/projected/reference_v5_output_completed"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONUNBUFFERED=1

mkdir -p "$OUT/logs" "$MERGED" "$METRICS"

"$PY" "$BASE/scripts/run_sourcenet_v61_free_run_pilot.py" \
  --checkpoint "$CKPT" \
  --config "$CONFIG" \
  --out-dir "$SHARD" \
  --samples 1024 \
  --start-index 0 \
  --seed 20260629 \
  --device cuda \
  --top-k 20 \
  --temperature 1.0 \
  --max-length 24576 \
  --grammar-mode v61_d0_full \
  --run-yosys

"$PY" "$BASE/scripts/merge_sourcenet_v61_free_run_shards.py" \
  --out-dir "$MERGED" \
  --shard "$SHARD" \
  --expected-count 1024

"$PY" "$BASE/eval_bridge/final_tables/evaluate_sourcenet_v61_v5_matched_view.py" \
  --merged-report "$MERGED/generation_report.json" \
  --out-dir "$METRICS" \
  --expected-attempts 1024 \
  --reference-count 2048 \
  --seed 20260623 \
  --max-length 12288 \
  --reference-cache-dir "$REFERENCE_CACHE" \
  --method-name Source-Net-V6.1-best4epoch-n1024-V5-matched-view

echo "V6.1 best-checkpoint n=1024 generation, Yosys, and V5 matched-view metrics complete."
