#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
DIRECTO_REPO="$ROOT/DIRECTO"
OUT="$ROOT/results/directo/phase_pilot_rrwp"
INPUT="$ROOT/results/directo/prepared_inputs/pilot"
PREP_PY="${DIRECTO_PREP_PY:-/path/to/conda/envs/autograph/bin/python}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT/logs" "$OUT/checkpoints" "$OUT/raw_outputs" "$OUT/decoded_graphs" "$OUT/eval_inputs"

archive_path() {
  local path="$1"
  local rel="${path#$OUT/}"
  local archive="$OUT/archive/$RUN_ID/$rel"
  if [[ -e "$path" ]]; then
    mkdir -p "$(dirname "$archive")"
    mv "$path" "$archive"
    echo "[DIRECTO] archived stale output: $path -> $archive"
  fi
}

if [[ "${DIRECTO_ARCHIVE_PREVIOUS_OUTPUT:-1}" == "1" ]]; then
  archive_path "$OUT/candidate_metrics.json"
  archive_path "$OUT/generation_report.json"
  archive_path "$OUT/training_summary.json"
  archive_path "$OUT/distribution_metrics.json"
  archive_path "$OUT/ref_metrics.pkl"
  archive_path "$OUT/decoded_graphs"
  archive_path "$OUT/raw_outputs"
  archive_path "$OUT/eval_inputs"
  archive_path "$OUT/checkpoints"
  archive_path "$OUT/logs/hydra_pilot_rrwp"
  mkdir -p "$OUT/logs" "$OUT/checkpoints" "$OUT/raw_outputs" "$OUT/decoded_graphs" "$OUT/eval_inputs"
fi

if [[ ! -f "$INPUT/dataset_meta.json" ]]; then
  echo "[DIRECTO] preparing pilot input dataset"
  "$PREP_PY" "$ROOT/scripts/prepare_gc_full_for_directo.py" --tier pilot
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate directo || {
  echo "ERROR: directo env not found. Create it from $DIRECTO_REPO/environment.yaml or use an env with DIRECTO dependencies."
  exit 2
}

export CUDA_VISIBLE_DEVICES="${DIRECTO_CUDA_VISIBLE_DEVICES:-0}"
export DIRECTO_BASELINE_EXPORT_DIR="$OUT"
export DIRECTO_MAX_DECODED_EXPORTS="${DIRECTO_MAX_DECODED_EXPORTS:-128}"
export DIRECTO_EXPORT_EDGE_MATRIX="${DIRECTO_EXPORT_EDGE_MATRIX:-0}"
export WANDB_MODE=disabled
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$DIRECTO_REPO:${PYTHONPATH:-}"

cd "$DIRECTO_REPO/src"
echo "[DIRECTO] run_id=$RUN_ID"
echo "[DIRECTO] output_dir=$OUT"
echo "[DIRECTO] starting CUDA preflight"
python - <<'PY'
import os
import sys
import torch

print("DIRECTO CUDA preflight:")
print(f"  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
print(f"  torch={torch.__version__}")
print(f"  torch.version.cuda={torch.version.cuda}")
print(f"  torch.cuda.is_available={torch.cuda.is_available()}")
print(f"  torch.cuda.device_count={torch.cuda.device_count()}")
if not torch.cuda.is_available():
    sys.exit("ERROR: DIRECTO pilot requires CUDA, but PyTorch cannot see a CUDA device.")
PY
echo "[DIRECTO] starting main.py"
python main.py \
  dataset=gc_full_pilot \
  general.name=phase_directo_pilot_rrwp \
  general.wandb=disabled \
  general.gpus=1 \
  general.check_val_every_n_epochs=1 \
  general.sample_every_val=9999 \
  general.samples_to_generate=0 \
  general.samples_to_save=0 \
  general.chains_to_save=0 \
  general.number_chain_steps=49 \
  general.final_model_samples_to_generate="${DIRECTO_FINAL_SAMPLES:-128}" \
  general.final_model_samples_to_save=0 \
  general.final_model_chains_to_save=0 \
  general.save_visualization=false \
  train.n_epochs="${DIRECTO_PILOT_EPOCHS:-5}" \
  train.batch_size="${DIRECTO_PILOT_BATCH_SIZE:-1}" \
  train.num_workers=0 \
  train.save_model=true \
  model.backbone=flow \
  model.extra_features=rrwp \
  model.rrwp_steps=20 \
  model.restart_prob=0.1 \
  model.diffusion_steps=50 \
  model.n_layers=2 \
  model.hidden_mlp_dims.X=64 \
  model.hidden_mlp_dims.E=32 \
  model.hidden_mlp_dims.y=32 \
  model.hidden_dims.dx=64 \
  model.hidden_dims.de=32 \
  model.hidden_dims.dy=32 \
  model.hidden_dims.n_head=4 \
  model.hidden_dims.dim_ffX=64 \
  model.hidden_dims.dim_ffE=32 \
  model.hidden_dims.dim_ffy=32 \
  hydra.run.dir="$OUT/logs/hydra_pilot_rrwp"
echo "[DIRECTO] finished main.py"
