#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 3 ]]; then
    echo "usage: $0 <gpu_id> <grammar_mode> <out_dir>" >&2
    exit 2
fi

GPU_ID="$1"
GRAMMAR_MODE="$2"
OUT_DIR="$3"

AUTOGRAPH_ROOT=/path/to/ELDA
PYTHON=/path/to/conda/envs/autograph/bin/python
FREE_RUN=/path/to/eda_synthesis_baselines/scripts/run_sourcenet_v61_free_run_pilot.py

CKPT=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/llama-s.ckpt
CONFIG=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/.hydra/config.yaml

mkdir -p "${OUT_DIR}/logs"

cd "${AUTOGRAPH_ROOT}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${FREE_RUN}" \
    --checkpoint "${CKPT}" \
    --config "${CONFIG}" \
    --out-dir "${OUT_DIR}" \
    --samples 1024 \
    --start-index 0 \
    --seed 20260629 \
    --device cuda \
    --top-k 20 \
    --temperature 1.0 \
    --max-length 24576 \
    --grammar-mode "${GRAMMAR_MODE}" \
    --run-yosys
