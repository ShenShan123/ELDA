#!/usr/bin/env bash
set -euo pipefail
cd /path/to/eda_synthesis_baselines/graphgpt
OUT="/path/to/eda_synthesis_baselines/results/graphgpt/graphgpt_tiny_or_checkpoint_smoke.log"
mkdir -p "$(dirname "$OUT")"
{
echo "GraphGPT tiny/checkpoint smoke placeholder."
echo "No full GraphGPT training is started by this script."
find . -maxdepth 4 -type f \( -iname '*ckpt*' -o -iname '*.pt' -o -iname '*.pth' \) | sort || true
} 2>&1 | tee "$OUT"
