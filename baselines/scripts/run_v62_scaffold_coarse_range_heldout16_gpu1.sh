#!/usr/bin/env bash
set -euo pipefail

GPU="${V62_GPU:-1}"
ROOT=/path/to/eda_synthesis_baselines
DESIGN=verilog_axis_axis_frame_length_adjust
OUT="$ROOT/results/source_net_v62/scaffold_coarse_range/$DESIGN"
CHECKPOINT=/path/to/ELDA/logs/train/V62_PROFILE_LM_6000_SCREEN/llama-s/0/runs/2026-07-12_16-50-45/llama-s.ckpt
CONFIG=/path/to/ELDA/logs/train/V62_PROFILE_LM_6000_SCREEN/llama-s/0/runs/2026-07-12_16-50-45/.hydra/config.yaml

cd "$ROOT"
mkdir -p "$OUT/logs"
for pid in $(seq 0 15); do
  ATTEMPT="$OUT/p${pid}/candidates/attempts/attempt_0000/report.json"
  if [[ -f "$ATTEMPT" ]]; then
    printf '[v62-heldout16] p%s attempt0 already recorded; skip\n' "$pid"
    continue
  fi
  printf '[v62-heldout16] p%s generation start\n' "$pid"
  CUDA_VISIBLE_DEVICES="$GPU" \
  /path/to/conda/envs/autograph/bin/python \
    scripts/run_sourcenet_v61_free_run_pilot.py \
    --checkpoint "$CHECKPOINT" \
    --config "$CONFIG" \
    --out-dir "$OUT/p${pid}/candidates" \
    --attempt-indices 0 \
    --seed $((20260713 + pid * 1000)) \
    --device cuda:0 \
    --top-k 7 \
    --temperature 1.0 \
    --max-length 24576 \
    --timeout-sec 1800 \
    --decode-policy panda \
    --grammar-mode v62_profile_full \
    --v62-profile-mode coarse \
    --v62-profile-json "$OUT/profiles/p${pid}.profile.json" \
    --run-yosys \
    2>&1 | tee "$OUT/logs/p${pid}.attempt0.log"
done
