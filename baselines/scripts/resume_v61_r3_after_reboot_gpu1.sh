#!/usr/bin/env bash
set -euo pipefail

AUTOGRAPH_ROOT=/path/to/ELDA
PYTHON=/path/to/conda/envs/autograph/bin/python
VALIDATOR=/path/to/eda_synthesis_baselines/scripts/validate_v61_final_ablation_training.py
R3_RESUME_CKPT=/path/to/ELDA/logs/train/V61_FINAL_R3_4epoch_scratch_adaptive_gc_bs1_parallel/llama-s/0/runs/2026-07-07_15-12-41/llama-s-periodic-step=8500.ckpt

RESULT_ROOT=/path/to/eda_synthesis_baselines/results/source_net_v61/final_representation_ablation_parallel
R3_STATUS_DIR="${RESULT_ROOT}/R3"
R3_RUN_NAME=V61_FINAL_R3_4epoch_scratch_adaptive_gc_bs1_parallel_resume_after_reboot
R3_PREFIX="${AUTOGRAPH_ROOT}/logs/train/${R3_RUN_NAME}/llama-s/0"

mkdir -p "${R3_STATUS_DIR}"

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

RUN_DIR="$(
    find "${R3_PREFIX}/runs" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' \
        | sort -n | tail -n 1 | cut -d' ' -f2-
)"
if [[ -z "${RUN_DIR}" ]]; then
    echo "ERROR: no Hydra run directory found for R3 resume." >&2
    exit 1
fi

"${PYTHON}" "${VALIDATOR}" \
    --run-dir "${RUN_DIR}" \
    --variant R3 \
    --tokenizer-version source_net_v6_1_r3_no_full_load_assignment_v1 \
    | tee "${R3_STATUS_DIR}/validation_after_reboot.log"

printf '%s\n' "${RUN_DIR}/llama-s.ckpt" > "${R3_STATUS_DIR}/best_checkpoint.txt"
echo "[$(date --iso-8601=seconds)] PASS R3: ${RUN_DIR}/llama-s.ckpt" | tee -a "${R3_STATUS_DIR}/status.txt"
