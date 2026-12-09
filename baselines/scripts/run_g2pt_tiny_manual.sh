#!/usr/bin/env bash
set -euo pipefail
cd /path/to/eda_synthesis_baselines/g2pt
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate g2pt_env
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0
OUT="/path/to/eda_synthesis_baselines/results/g2pt/g2pt_tiny_manual.log"
mkdir -p "$(dirname "$OUT")"
{
echo "Manual tiny G2PT smoke placeholder."
echo "Run checkpoint/sample command here after checkpoint is confirmed."
python sample.py --help || true
} 2>&1 | tee "$OUT"
