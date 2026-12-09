#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/eda_synthesis_baselines
OUT="$ROOT/results/source_net_v61/full_design_stitch/verilog_axi_axi_axil_adapter/v61_scaffold_reuse_tables_best7_all16"
CKPT=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/llama-s.ckpt
CFG=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/.hydra/config.yaml
MANIFEST=/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/manifests/verilog_axi_axi_axil_adapter.pt

mkdir -p "$OUT/logs"
cd "$ROOT"

echo "[v61-scaffold-full] out=$OUT"
echo "[v61-scaffold-full] checkpoint=$CKPT"

for PID in $(seq 0 15); do
  PART_OUT="$OUT/partition_$(printf '%02d' "$PID")"
  if [[ -f "$PART_OUT/free_run/generation_report.json" && -f "$PART_OUT/free_run/attempts/attempt_0000/decoded_graph.pt" ]]; then
    echo "[v61-scaffold-full] partition $PID already complete"
    continue
  fi
  mkdir -p "$PART_OUT/logs"
  echo "[v61-scaffold-full] generating partition $PID"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" \
  PYTHONUNBUFFERED=1 \
  /path/to/conda/envs/autograph/bin/python \
    scripts/run_sourcenet_v61_free_run_pilot.py \
    --checkpoint "$CKPT" \
    --config "$CFG" \
    --out-dir "$PART_OUT/free_run" \
    --samples 1 \
    --start-index 0 \
    --seed $((20260709 + PID)) \
    --device cuda \
    --top-k 20 \
    --temperature 1.0 \
    --max-length 24576 \
    --grammar-mode v61_scaffold_reuse_tables \
    --target-manifest "$MANIFEST" \
    --target-partition-id "$PID" \
    --reuse-target-tables \
    --run-yosys \
    2>&1 | tee "$PART_OUT/logs/generation.log"
done

echo "[v61-scaffold-full] stitching all generated partitions"
/path/to/conda/envs/autograph/bin/python \
  scripts/scaffold_replace_v61_generated_all.py \
  --manifest "$MANIFEST" \
  --replacement-root "$OUT" \
  --replacement-pattern 'partition_{partition_id:02d}/free_run/attempts/attempt_0000/decoded_graph.pt' \
  --out-dir "$OUT/scaffold_replace_all16" \
  2>&1 | tee "$OUT/logs/scaffold_replace_all16.log"

echo "[v61-scaffold-full] complete"
