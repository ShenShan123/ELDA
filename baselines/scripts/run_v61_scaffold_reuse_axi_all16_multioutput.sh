#!/usr/bin/env bash
set -euo pipefail

cd /path/to/eda_synthesis_baselines

ROOT=/path/to/eda_synthesis_baselines/results/source_net_v61/scaffold_reuse_tables_verilog_axi_axi_axil_adapter_all16_best7_multioutput
CKPT=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/llama-s.ckpt
CFG=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/.hydra/config.yaml
MANIFEST=/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/manifests/verilog_axi_axi_axil_adapter.pt
SOURCE_GRAPH=/path/to/elda_data/external_benchmarks_nangate45_expand/verilog_axi_axi_axil_adapter/verilog_axi_axi_axil_adapter_1_1_yosys.pt

mkdir -p "$ROOT/logs"

for pid in $(seq 0 15); do
  OUT="$ROOT/p${pid}"
  if [[ -f "$OUT/free_run/attempts/attempt_0000/decoded_graph.pt" ]]; then
    echo "[v61-scaffold-multioutput] p${pid}: decoded graph exists, skip generation"
    continue
  fi
  mkdir -p "$OUT/logs"
  echo "[v61-scaffold-multioutput] p${pid}: generation start"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  PYTHONUNBUFFERED=1 \
  /path/to/conda/envs/autograph/bin/python \
    scripts/run_sourcenet_v61_free_run_pilot.py \
    --checkpoint "$CKPT" \
    --config "$CFG" \
    --out-dir "$OUT/free_run" \
    --samples 1 \
    --start-index 0 \
    --seed $((20260709 + pid)) \
    --device cuda \
    --top-k 20 \
    --temperature 1.0 \
    --max-length 24576 \
    --grammar-mode v61_scaffold_reuse_tables \
    --target-manifest "$MANIFEST" \
    --target-partition-id "$pid" \
    --reuse-target-tables \
    --run-yosys \
    2>&1 | tee "$OUT/logs/generation.log"
done

ASSEMBLY="$ROOT/scaffold_replace_all16"
/path/to/conda/envs/autograph/bin/python \
  scripts/scaffold_replace_v61_generated_all.py \
  --manifest "$MANIFEST" \
  --replacement-root "$ROOT" \
  --replacement-pattern 'p{partition_id}/free_run/attempts/attempt_0000/decoded_graph.pt' \
  --partition-ids all \
  --out-dir "$ASSEMBLY" \
  2>&1 | tee "$ROOT/logs/scaffold_replace_all16.log"

/path/to/conda/envs/autograph/bin/python \
  scripts/project_scaffold_hybrid_to_gc_full_view.py \
  --input-graph "$ASSEMBLY/hybrid_generated_replace_all.pt" \
  --source-graph "$SOURCE_GRAPH" \
  --out-graph "$ASSEMBLY/hybrid_generated_replace_all_gc_full_projected.pt" \
  --out-report "$ASSEMBLY/gc_full_projection_report.json" \
  2>&1 | tee "$ROOT/logs/gc_full_projection.log"

/path/to/conda/envs/autograph/bin/python \
  scripts/audit_scaffold_replacement_edge_breakdown.py \
  --manifest "$MANIFEST" \
  --replacement-root "$ROOT" \
  --replacement-pattern 'p{partition_id}/free_run/attempts/attempt_0000/decoded_graph.pt' \
  --hybrid-graph "$ASSEMBLY/hybrid_generated_replace_all.pt" \
  --out-json "$ASSEMBLY/edge_breakdown_audit.json" \
  2>&1 | tee "$ROOT/logs/edge_breakdown_audit.log"

echo "[v61-scaffold-multioutput] done: $ROOT"
