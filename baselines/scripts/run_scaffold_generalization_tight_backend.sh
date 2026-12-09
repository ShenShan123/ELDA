#!/usr/bin/env bash
set -euo pipefail

ORFS=/path/to/openroad/OpenROAD-flow-scripts/flow
ROOT=/path/to/eda_synthesis_baselines/reports/final_baseline/phase10_9_scaffold_generalization_tight_backend
export PATH=/path/to/conda/envs/openroad/bin:$PATH

for scale in medium small large; do
  for method in v61 autograph g2pt digress; do
    config="$ROOT/$scale/$method/config.mk"
    log="$ROOT/$scale/$method/orfs_tight.log"
    top="scaffold_${scale}_${method}_tight"
    gds="$ORFS/results/nangate45/$top/tight/6_final.gds"
    if [[ -s "$gds" ]]; then
      echo "[tight-backend] skip completed scale=$scale method=$method gds=$gds"
      continue
    fi
    echo "[tight-backend] start scale=$scale method=$method"
    make -C "$ORFS" DESIGN_CONFIG="$config" FLOW_VARIANT=tight clean_all
    make -C "$ORFS" DESIGN_CONFIG="$config" FLOW_VARIANT=tight 2>&1 | tee "$log"
    echo "[tight-backend] done scale=$scale method=$method"
  done
done
