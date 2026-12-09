#!/usr/bin/env bash
set -euo pipefail
GPU="${V62_GPU:-1}"
MAX_ATTEMPTS="${V62_MAX_ATTEMPTS:-8}"
ROOT=/path/to/eda_synthesis_baselines
DESIGN=verilog_axis_axis_frame_length_adjust
OUT="$ROOT/results/source_net_v62/scaffold_coarse_range/$DESIGN"
CKPT=/path/to/ELDA/logs/train/V62_PROFILE_LM_6000_SCREEN/llama-s/0/runs/2026-07-12_16-50-45/llama-s.ckpt
CFG=/path/to/ELDA/logs/train/V62_PROFILE_LM_6000_SCREEN/llama-s/0/runs/2026-07-12_16-50-45/.hydra/config.yaml
cd "$ROOT"
for pid in $(seq 0 15); do
  success=0
  for attempt in $(seq 0 $((MAX_ATTEMPTS - 1))); do
    report="$OUT/p${pid}/candidates/attempts/attempt_$(printf '%04d' "$attempt")/report.json"
    if [[ -f "$report" ]] && grep -q '"strict_pass": true' "$report" && grep -q '"yosys_valid": true' "$report"; then
      success=1; break
    fi
  done
  (( success == 1 )) && continue
  for attempt in $(seq 1 $((MAX_ATTEMPTS - 1))); do
    report="$OUT/p${pid}/candidates/attempts/attempt_$(printf '%04d' "$attempt")/report.json"
    [[ -f "$report" ]] && continue
    printf '[v62-retry] p%s attempt=%s\n' "$pid" "$attempt"
    CUDA_VISIBLE_DEVICES="$GPU" /path/to/conda/envs/autograph/bin/python \
      scripts/run_sourcenet_v61_free_run_pilot.py \
      --checkpoint "$CKPT" --config "$CFG" \
      --out-dir "$OUT/p${pid}/candidates" --attempt-indices "$attempt" \
      --seed $((20260713 + pid * 1000)) --device cuda:0 --top-k 7 --temperature 1.0 \
      --max-length 24576 --timeout-sec 1800 --decode-policy panda \
      --grammar-mode v62_profile_full --v62-profile-mode coarse \
      --v62-profile-json "$OUT/profiles/p${pid}.profile.json" --run-yosys \
      2>&1 | tee "$OUT/logs/p${pid}.attempt${attempt}.log"
    if grep -q '"strict_pass": true' "$report" && grep -q '"yosys_valid": true' "$report"; then
      success=1; break
    fi
  done
  (( success == 1 )) || { printf '[v62-retry] p%s exhausted budget\n' "$pid"; exit 2; }
done
