#!/usr/bin/env bash
set -euo pipefail

cd /path/to/eda_synthesis_baselines/g2pt
export PYTHONPATH=$PWD:${PYTHONPATH:-}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate g2pt_env
PYTHON_BIN="$(which python)"
if [ "$PYTHON_BIN" != "/path/to/conda/envs/g2pt_env/bin/python" ]; then
  PYTHON_BIN="/path/to/conda/envs/g2pt_env/bin/python"
fi

# Phase 1.1 smoke only. No training, no full generation, no controlled k32 assembly.
"$PYTHON_BIN" - <<'PY'
import datasets
print('datasets path:', datasets.__file__)
print('datasets version:', getattr(datasets, '__version__', 'unknown'))
print('has IterableDataset:', hasattr(datasets, 'IterableDataset'))
PY
"$PYTHON_BIN" -c "import model; import datasets_utils; print('import_ok')"
"$PYTHON_BIN" sample.py --help
