#!/usr/bin/env bash
set -euo pipefail

AUTOGRAPH_ROOT=/path/to/ELDA
PYTHON=/path/to/conda/envs/autograph/bin/python
FREE_RUN=/path/to/eda_synthesis_baselines/scripts/run_sourcenet_v61_free_run_pilot.py
VALIDATOR=/path/to/eda_synthesis_baselines/scripts/validate_v61_final_ablation_training.py

DECODER_CKPT=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/llama-s.ckpt
DECODER_CONFIG=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/.hydra/config.yaml
R3_RESUME_CKPT=/path/to/ELDA/logs/train/V61_FINAL_R3_4epoch_scratch_adaptive_gc_bs1_parallel/llama-s/0/runs/2026-07-07_15-12-41/llama-s-periodic-step=8500.ckpt

D0_OUT=/path/to/eda_synthesis_baselines/results/source_net_v61/topology_safe_mask_n1024_best7epoch
D1_OUT=/path/to/eda_synthesis_baselines/results/source_net_v61/decoder_ablation_best7epoch_final_20260706/D1_v61_d1_no_gale_ryser/free_run
D2_OUT=/path/to/eda_synthesis_baselines/results/source_net_v61/decoder_ablation_best7epoch_final_20260706/D2_v61_d2_no_same_cell_exclusion/free_run

RESULT_ROOT=/path/to/eda_synthesis_baselines/results/source_net_v61/final_representation_ablation_parallel
R3_STATUS_DIR="${RESULT_ROOT}/R3"
R3_RUN_NAME=V61_FINAL_R3_4epoch_scratch_adaptive_gc_bs1_parallel_resume_after_reboot
R3_PREFIX="${AUTOGRAPH_ROOT}/logs/train/${R3_RUN_NAME}/llama-s/0"

MASTER_LOG=/path/to/eda_synthesis_baselines/results/source_net_v61/resume_after_reboot_d0_d1_d2_r3_master.log

mkdir -p "${D0_OUT}/logs" "${D1_OUT}/logs" "${D2_OUT}/logs" "${R3_STATUS_DIR}"

count_reports() {
    local out_dir="$1"
    local attempt_dir="${out_dir}/attempts"
    local n
    if [[ ! -d "${attempt_dir}" ]]; then
        echo 0
        return 0
    fi
    set +o pipefail
    n="$(find "${attempt_dir}" -name report.json 2>/dev/null | wc -l || true)"
    set -o pipefail
    echo "${n//[[:space:]]/}"
}

run_decoder() {
    local gpu="$1"
    local mode="$2"
    local out_dir="$3"
    local log_file="$4"
    (
        set -euo pipefail
        cd "${AUTOGRAPH_ROOT}"
        export CUDA_DEVICE_ORDER=PCI_BUS_ID
        export CUDA_VISIBLE_DEVICES="${gpu}"
        export HYDRA_FULL_ERROR=1
        export PYTHONUNBUFFERED=1
        export TOKENIZERS_PARALLELISM=false
        "${PYTHON}" "${FREE_RUN}" \
            --checkpoint "${DECODER_CKPT}" \
            --config "${DECODER_CONFIG}" \
            --out-dir "${out_dir}" \
            --samples 1024 \
            --start-index 0 \
            --seed 20260629 \
            --device cuda \
            --top-k 20 \
            --temperature 1.0 \
            --max-length 24576 \
            --grammar-mode "${mode}" \
            --run-yosys
    ) > "${log_file}" 2>&1 &
    LAST_PID="$!"
}

run_r3_resume() {
    local log_file="$1"
    (
        set -euo pipefail
        cd "${AUTOGRAPH_ROOT}"
        export CUDA_DEVICE_ORDER=PCI_BUS_ID
        export CUDA_VISIBLE_DEVICES=1
        export HYDRA_FULL_ERROR=1
        export PYTHONUNBUFFERED=1
        export TOKENIZERS_PARALLELISM=false
        export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

        echo "[$(date --iso-8601=seconds)] START R3 resume from ${R3_RESUME_CKPT}" | tee "${R3_STATUS_DIR}/status.txt"

        "${PYTHON}" train.py \
            experiment=circuit_source_net_v61_r3_no_full_load_assignment \
            seed=0 \
            wandb=false \
            final_test_num_samples=0 \
            datamodule.batch_size=1 \
            datamodule.num_workers=0 \
            datamodule.max_length=24576 \
            datamodule.truncation_length=null \
            datamodule.no_silent_truncate=true \
            model.gradient_checkpointing=false \
            train.adaptive_gradient_checkpointing=true \
            train.adaptive_gradient_checkpointing_threshold=16384 \
            train.grammar_mask=false \
            train.initialize_from_checkpoint=null \
            "train.resume_from_checkpoint='${R3_RESUME_CKPT}'" \
            train.periodic_checkpoint_steps=500 \
            trainer.devices=1 \
            trainer.strategy=auto \
            trainer.precision=bf16-true \
            +trainer.max_epochs=4 \
            trainer.max_steps=85596 \
            trainer.accumulate_grad_batches=8 \
            trainer.val_check_interval=1.0 \
            trainer.check_val_every_n_epoch=1 \
            trainer.limit_train_batches=1.0 \
            trainer.limit_val_batches=1.0 \
            trainer.num_sanity_val_steps=0 \
            train.lr_scheduler.warmup_steps=855.96 \
            train.lr_scheduler.max_steps=77036.4 \
            "logs.prefix=logs/train/${R3_RUN_NAME}/llama-s/0"

        local run_dir
        run_dir="$(
            find "${R3_PREFIX}/runs" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' \
                | sort -n | tail -n 1 | cut -d' ' -f2-
        )"
        if [[ -z "${run_dir}" ]]; then
            echo "ERROR: no Hydra run directory found for R3 resume." >&2
            exit 1
        fi

        "${PYTHON}" "${VALIDATOR}" \
            --run-dir "${run_dir}" \
            --variant R3 \
            --tokenizer-version source_net_v6_1_r3_no_full_load_assignment_v1 \
            | tee "${R3_STATUS_DIR}/validation_after_reboot.log"

        printf '%s\n' "${run_dir}/llama-s.ckpt" > "${R3_STATUS_DIR}/best_checkpoint.txt"
        echo "[$(date --iso-8601=seconds)] PASS R3: ${run_dir}/llama-s.ckpt" | tee -a "${R3_STATUS_DIR}/status.txt"
    ) > "${log_file}" 2>&1 &
    LAST_PID="$!"
}

{
    echo "[$(date --iso-8601=seconds)] launch D0/D1/D2/R3 after reboot"
    echo "D0 out: ${D0_OUT}"
    echo "D1 out: ${D1_OUT}"
    echo "D2 out: ${D2_OUT}"
    echo "R3 resume checkpoint: ${R3_RESUME_CKPT}"
} | tee "${MASTER_LOG}"

run_decoder 0 v61_d0_topology_safe "${D0_OUT}" "${D0_OUT}/logs/resume_after_reboot_gpu0.log"
D0_PID="${LAST_PID}"
run_decoder 2 v61_d1_no_gale_ryser "${D1_OUT}" "${D1_OUT}/logs/resume_after_reboot_gpu2.log"
D1_PID="${LAST_PID}"
run_decoder 2 v61_d2_no_same_cell_exclusion "${D2_OUT}" "${D2_OUT}/logs/resume_after_reboot_gpu2.log"
D2_PID="${LAST_PID}"
run_r3_resume "${R3_STATUS_DIR}/resume_after_reboot_gpu1.log"
R3_PID="${LAST_PID}"

{
    echo "D0 pid=${D0_PID} gpu=0 log=${D0_OUT}/logs/resume_after_reboot_gpu0.log"
    echo "D1 pid=${D1_PID} gpu=2 log=${D1_OUT}/logs/resume_after_reboot_gpu2.log"
    echo "D2 pid=${D2_PID} gpu=2 log=${D2_OUT}/logs/resume_after_reboot_gpu2.log"
    echo "R3 pid=${R3_PID} gpu=1 log=${R3_STATUS_DIR}/resume_after_reboot_gpu1.log"
    echo "[$(date --iso-8601=seconds)] launcher waiting for child jobs"
} | tee -a "${MASTER_LOG}"

wait "${D0_PID}" "${D1_PID}" "${D2_PID}" "${R3_PID}"
echo "[$(date --iso-8601=seconds)] all launched jobs finished" | tee -a "${MASTER_LOG}"
