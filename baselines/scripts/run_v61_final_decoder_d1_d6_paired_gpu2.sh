#!/usr/bin/env bash
set -euo pipefail

BASE=/path/to/eda_synthesis_baselines
SINGLE="${BASE}/scripts/run_v61_final_decoder_single_gpu2.sh"
ROOT="${BASE}/results/source_net_v61/decoder_ablation_best7epoch_final_20260706"
mkdir -p "${ROOT}"

run_pair() {
    local left="$1"
    local right="$2"
    echo "[$(date --iso-8601=seconds)] starting ${left} + ${right}" \
        | tee -a "${ROOT}/queue.status"
    "${SINGLE}" "${left}" > "${ROOT}/${left}.queue.log" 2>&1 &
    local left_pid=$!
    "${SINGLE}" "${right}" > "${ROOT}/${right}.queue.log" 2>&1 &
    local right_pid=$!

    local failed=0
    wait "${left_pid}" || failed=1
    wait "${right_pid}" || failed=1
    if [[ "${failed}" -ne 0 ]]; then
        echo "ERROR: ${left}/${right} pair failed; later pairs not started." \
            | tee -a "${ROOT}/queue.status" >&2
        exit 1
    fi
    echo "[$(date --iso-8601=seconds)] completed ${left} + ${right}" \
        | tee -a "${ROOT}/queue.status"
}

run_pair D1 D2
run_pair D3 D4
run_pair D5 D6
echo "[$(date --iso-8601=seconds)] D1-D6 complete" \
    | tee -a "${ROOT}/queue.status"
