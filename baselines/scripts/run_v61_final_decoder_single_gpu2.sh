#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 D1|D2|D3|D4|D5|D6" >&2
    exit 2
fi

ID="${1^^}"
case "${ID}" in
    D1) MODE=v61_d1_no_gale_ryser ;;
    D2) MODE=v61_d2_no_same_cell_exclusion ;;
    D3) MODE=v61_d3_no_source_budget_mask ;;
    D4) MODE=v61_d4_no_demand_exactly_once_mask ;;
    D5) MODE=v61_d5_no_completion_eos_gate ;;
    D6) MODE=v61_d6_no_topology_safety ;;
    *)
        echo "Unknown decoder ablation: ${ID}" >&2
        exit 2
        ;;
esac

BASE=/path/to/eda_synthesis_baselines
AUTOGRAPH=/path/to/ELDA
RUN="${AUTOGRAPH}/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05"
CHECKPOINT="${RUN}/llama-s.ckpt"
CONFIG="${RUN}/.hydra/config.yaml"
PY=/path/to/conda/envs/autograph/bin/python
DRIVER="${BASE}/scripts/run_sourcenet_v61_free_run_pilot.py"
ROOT="${BASE}/results/source_net_v61/decoder_ablation_best7epoch_final_20260706"
OUT="${ROOT}/${ID}_${MODE}"

EXPECTED_MODEL_SHA=70fe9eab6885839a4179b45d5438b24af9a80e7e485883bf55f6b247909e7596
EXPECTED_CODE_SHA=a39ef0378aeb82bd60cd3960eaf0bdeaac98ca6517052a38d0e66f4e14104de0
MODEL_SHA="$(sha256sum "${CHECKPOINT}" | cut -d' ' -f1)"
CODE_SHA="$(sha256sum "${AUTOGRAPH}/autograph/models/seq_models.py" | cut -d' ' -f1)"
if [[ "${MODEL_SHA}" != "${EXPECTED_MODEL_SHA}" ]]; then
    echo "ERROR: checkpoint hash changed: ${MODEL_SHA}" >&2
    exit 1
fi
if [[ "${CODE_SHA}" != "${EXPECTED_CODE_SHA}" ]]; then
    echo "ERROR: decoder code hash changed: ${CODE_SHA}" >&2
    exit 1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256

mkdir -p "${OUT}/logs"
cd "${AUTOGRAPH}"

if [[ -f "${OUT}/free_run/generation_report.json" ]]; then
    echo "ERROR: completed result already exists: ${OUT}/free_run" >&2
    exit 1
fi

"${PY}" "${DRIVER}" \
    --checkpoint "${CHECKPOINT}" \
    --config "${CONFIG}" \
    --out-dir "${OUT}/free_run" \
    --samples 1024 \
    --start-index 0 \
    --seed 20260629 \
    --device cuda \
    --top-k 20 \
    --temperature 1.0 \
    --max-length 24576 \
    --grammar-mode "${MODE}" \
    --run-yosys \
    > "${OUT}/logs/generation.log" 2>&1

