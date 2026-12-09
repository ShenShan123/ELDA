#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
DIRECTO_REPO="$ROOT/DIRECTO"
ENV_NAME="directo"
LOG="$ROOT/results/directo/reports/directo_env_setup_commands.log"
mkdir -p "$(dirname "$LOG")"

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "ERROR: $ENV_NAME already exists; refusing to overwrite." | tee "$LOG"
  exit 2
fi

{
  echo "===== DIRECTO env setup ====="
  date
  echo "ROOT=$ROOT"
  echo "DIRECTO_REPO=$DIRECTO_REPO"
  echo "ENV_NAME=$ENV_NAME"

  echo
  echo "===== create conda env from DIRECTO/environment.yaml ====="
  cd "$DIRECTO_REPO"
  conda env create -f environment.yaml

  echo
  echo "===== activate env ====="
  conda activate "$ENV_NAME"
  which python
  python -V

  echo
  echo "===== import smoke ====="
  python - <<'PY'
import sys
print("sys.executable:", sys.executable)
import graph_tool as gt
print("graph_tool: ok")
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
import torch_geometric
print("torch_geometric:", torch_geometric.__version__)
import pytorch_lightning as pl
print("pytorch_lightning:", pl.__version__)
import hydra
print("hydra: ok")
PY
} 2>&1 | tee "$LOG"
