#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
DIGRESS_REPO="$ROOT/DiGress"
ENV_NAME="digress_env"
LOG="$ROOT/results/digress/reports/digress_env_setup_commands.log"
mkdir -p "$(dirname "$LOG")"

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "ERROR: $ENV_NAME already exists; refusing to overwrite." | tee "$LOG"
  exit 2
fi

{
  echo "===== DiGress env setup ====="
  date
  echo "ROOT=$ROOT"
  echo "DIGRESS_REPO=$DIGRESS_REPO"
  echo "ENV_NAME=$ENV_NAME"
  echo
  echo "===== create conda env ====="
  conda create -c conda-forge -n "$ENV_NAME" rdkit=2023.03.2 graph-tool=2.45 python=3.9 -y

  echo
  echo "===== activate env ====="
  conda activate "$ENV_NAME"
  which python
  python -V

  echo
  echo "===== install torch cu118 ====="
  python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118

  echo
  echo "===== install DiGress requirements ====="
  python -m pip install -r "$DIGRESS_REPO/requirements.txt"

  echo
  echo "===== install DiGress editable ====="
  python -m pip install -e "$DIGRESS_REPO"

  echo
  echo "===== compile orca ====="
  if command -v g++ >/dev/null 2>&1; then
    (cd "$DIGRESS_REPO/src/analysis/orca" && g++ -O2 -std=c++11 -o orca orca.cpp)
  else
    echo "WARNING: g++ not found; ORCA compilation skipped."
  fi

  echo
  echo "===== import smoke ====="
  python - <<'PY'
import sys
print("sys.executable:", sys.executable)
import graph_tool as gt
print("graph_tool: ok")
import torch
print("torch:", torch.__version__)
try:
    import torch_geometric
    print("torch_geometric:", torch_geometric.__version__)
except Exception as exc:
    print("torch_geometric_import_error:", repr(exc))
    raise
import pytorch_lightning as pl
print("pytorch_lightning:", pl.__version__)
from rdkit import Chem
print("rdkit: ok")
PY
} 2>&1 | tee "$LOG"
