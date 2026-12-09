#!/usr/bin/env bash
set -euo pipefail

# Phase 1 smoke commands only. Do not run large training/generation here.
cd /path/to/eda_synthesis_baselines/autograph_native
export PYTHONPATH=$PWD:${PYTHONPATH:-}
/path/to/conda/envs/autograph/bin/python -c import autograph; print('import_ok')
/path/to/conda/envs/autograph/bin/python train.py --help
