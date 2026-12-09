#!/usr/bin/env bash
set -euo pipefail

# Phase 1 smoke commands only. Do not run large training/generation here.
cd /path/to/eda_synthesis_baselines/graphgpt
export PYTHONPATH=$PWD:${PYTHONPATH:-}
/path/to/conda/envs/autograph/bin/python -c import src; print('import_ok')
/path/to/conda/envs/autograph/bin/python tests/test_forward_minimal.py
