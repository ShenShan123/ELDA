#!/usr/bin/env bash
set -euo pipefail

: "${V62_CKPT:?set V62_CKPT}"
: "${V62_CONFIG:?set V62_CONFIG}"
: "${V62_VARIANT:?free_lm|profile_only|profile_feasible|full_panda}"
: "${V62_STRATUM:?profile_free|common|rare_cell|mux|aoi_oai|high_pin|heldout_combination}"
: "${V62_GPU:?set physical GPU index}"

ROOT=/path/to/eda_synthesis_baselines
SCHEDULE_ROOT="$ROOT/results/source_net_v62/frozen_eval_profile_schedules"
SCHEDULE="$SCHEDULE_ROOT/v62_eval_schedule_${V62_STRATUM}.jsonl"
SAMPLES="${V62_SAMPLES:-1024}"
SEED="${V62_SEED:-20260712}"
TIMEOUT="${V62_TIMEOUT_SEC:-1800}"
OUT_ROOT="${V62_OUT_ROOT:-$ROOT/results/source_net_v62/formal_eval}"
OUT="$OUT_ROOT/${V62_VARIANT}/${V62_STRATUM}"

[[ -s "$V62_CKPT" ]] || { echo "missing checkpoint: $V62_CKPT" >&2; exit 2; }
[[ -s "$V62_CONFIG" ]] || { echo "missing config: $V62_CONFIG" >&2; exit 2; }
[[ -s "$SCHEDULE" ]] || { echo "missing frozen schedule: $SCHEDULE" >&2; exit 2; }
[[ "$SAMPLES" -le "$(wc -l < "$SCHEDULE")" ]] || {
  echo "requested samples exceed frozen schedule length" >&2; exit 2;
}

case "$V62_VARIANT" in
  free_lm)
    [[ "$V62_STRATUM" == profile_free ]] || {
      echo "Free LM has no profile prefix and only supports profile_free." >&2; exit 2;
    }
    POLICY=unconstrained_lm
    GRAMMAR=v62_profile_only_lm
    ;;
  profile_only)
    POLICY=unconstrained_lm
    GRAMMAR=v62_profile_only_lm
    ;;
  profile_feasible)
    POLICY=panda
    GRAMMAR=v62_profile_feasible_lm
    ;;
  full_panda)
    POLICY=panda
    GRAMMAR=v62_profile_full
    ;;
  *) echo "unknown V62_VARIANT=$V62_VARIANT" >&2; exit 2 ;;
esac

mkdir -p "$OUT/logs"
ACTIVE_SCHEDULE="$OUT/frozen_schedule_subset.jsonl"
head -n "$SAMPLES" "$SCHEDULE" > "$ACTIVE_SCHEDULE"
cd "$ROOT"
CUDA_VISIBLE_DEVICES="$V62_GPU" PYTHONUNBUFFERED=1 \
/path/to/conda/envs/autograph/bin/python \
  scripts/run_sourcenet_v61_free_run_pilot.py \
  --checkpoint "$V62_CKPT" \
  --config "$V62_CONFIG" \
  --out-dir "$OUT/free_run" \
  --samples "$SAMPLES" \
  --start-index 0 \
  --seed "$SEED" \
  --device cuda \
  --top-k 20 \
  --temperature 1.0 \
  --max-length 24576 \
  --timeout-sec "$TIMEOUT" \
  --decode-policy "$POLICY" \
  --grammar-mode "$GRAMMAR" \
  --v62-profile-schedule "$ACTIVE_SCHEDULE" \
  --run-yosys \
  2>&1 | tee "$OUT/logs/generation.log"

/path/to/conda/envs/autograph/bin/python \
  scripts/summarize_sourcenet_v62_profile_run.py \
  --run-dir "$OUT/free_run" \
  --schedule "$ACTIVE_SCHEDULE" \
  --train-object-fingerprints \
    "$ROOT/results/source_net_v62/train_object_fingerprints/v61_train_object_fingerprints.txt" \
  --out "$OUT/v62_profile_run_summary.json"
