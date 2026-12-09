#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
DIRECTO_REPO="$ROOT/DIRECTO"
OUT="$ROOT/results/directo/phase_full_optional_rrwp"
INPUT="$ROOT/results/directo/prepared_inputs/full_optional"
PREP_PY="${DIRECTO_PREP_PY:-/path/to/conda/envs/autograph/bin/python}"
mkdir -p "$OUT/logs" "$OUT/checkpoints" "$OUT/raw_outputs" "$OUT/decoded_graphs" "$OUT/eval_inputs"

if [[ ! -f "$INPUT/dataset_meta.json" ]]; then
  "$PREP_PY" "$ROOT/scripts/prepare_gc_full_for_directo.py" --tier full_optional
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate directo || {
  echo "ERROR: directo env not found. Create it from $DIRECTO_REPO/environment.yaml or use an env with DIRECTO dependencies."
  exit 2
}

export CUDA_VISIBLE_DEVICES="${DIRECTO_CUDA_VISIBLE_DEVICES:-0}"
export DIRECTO_BASELINE_EXPORT_DIR="$OUT"
export WANDB_MODE=disabled
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export PYTHONPATH="$DIRECTO_REPO:${PYTHONPATH:-}"

cd "$DIRECTO_REPO/src"
python main.py \
  dataset=gc_full_full_optional \
  general.name=phase_directo_full_optional_rrwp \
  general.wandb=disabled \
  general.gpus=1 \
  general.check_val_every_n_epochs=1 \
  general.sample_every_val=9999 \
  general.samples_to_generate=0 \
  general.samples_to_save=0 \
  general.chains_to_save=0 \
  general.number_chain_steps=49 \
  general.final_model_samples_to_generate=1024 \
  general.final_model_samples_to_save=0 \
  general.final_model_chains_to_save=0 \
  general.save_visualization=false \
  train.n_epochs="${DIRECTO_FULL_EPOCHS:-2}" \
  train.batch_size="${DIRECTO_FULL_BATCH_SIZE:-1}" \
  train.num_workers="${DIRECTO_NUM_WORKERS:-0}" \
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
  hydra.run.dir="$OUT/logs/hydra_full_optional_rrwp"
