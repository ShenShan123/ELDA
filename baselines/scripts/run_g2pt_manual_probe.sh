#!/usr/bin/env bash
set -u
OUT="/path/to/eda_synthesis_baselines/results/g2pt/g2pt_manual_probe.log"
mkdir -p "$(dirname "$OUT")"
{
echo "===== G2PT manual GPU probe ====="
date
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate g2pt_env
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0
which python
python - <<'PY'
import os, sys, torch
print("sys.executable:", sys.executable)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch.__version__:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.cuda.device_count():", torch.cuda.device_count())
if torch.cuda.is_available():
    print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
PY
nvidia-smi || true
} 2>&1 | tee "$OUT"
