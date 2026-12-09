#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 R1|R2|R3|R4" >&2
    exit 2
fi

VARIANT="${1^^}"
case "${VARIANT}" in
    R1)
        EXPERIMENT=circuit_source_net_v61_r1_no_boundary_identity
        TOKENIZER_VERSION=source_net_v6_1_r1_no_boundary_identity_v1
        ;;
    R2)
        EXPERIMENT=circuit_source_net_v61_r2_no_per_source_budget
        TOKENIZER_VERSION=source_net_v6_1_r2_no_per_source_budget_v1
        ;;
    R3)
        EXPERIMENT=circuit_source_net_v61_r3_no_full_load_assignment
        TOKENIZER_VERSION=source_net_v6_1_r3_no_full_load_assignment_v1
        ;;
    R4)
        EXPERIMENT=circuit_source_net_v61_r4_cell_level_demand
        TOKENIZER_VERSION=source_net_v6_1_r4_cell_level_demand_v1
        ;;
    *)
        echo "Unknown variant: ${VARIANT}; expected R1, R2, R3, or R4." >&2
        exit 2
        ;;
esac

AUTOGRAPH_ROOT=/path/to/ELDA
PYTHON=/path/to/conda/envs/autograph/bin/python
VALIDATOR=/path/to/eda_synthesis_baselines/scripts/validate_v61_final_ablation_training.py
RESULT_ROOT=/path/to/eda_synthesis_baselines/results/source_net_v61/final_representation_ablation_parallel
RUN_NAME="V61_FINAL_${VARIANT}_4epoch_scratch_adaptive_gc_bs1_parallel"
PREFIX="${AUTOGRAPH_ROOT}/logs/train/${RUN_NAME}/llama-s/0"
STATUS_DIR="${RESULT_ROOT}/${VARIANT}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${STATUS_DIR}"
cd "${AUTOGRAPH_ROOT}"

if ! nvidia-smi -i 1 >/dev/null 2>&1; then
    echo "ERROR: physical GPU 1 is unavailable." >&2
    exit 1
fi

if find "${PREFIX}/runs" -mindepth 2 -maxdepth 2 \
    -name final_ablation_training_manifest.json -print -quit 2>/dev/null \
    | grep -q .; then
    echo "ERROR: ${VARIANT} already has a validated final parallel run." >&2
    exit 1
fi

echo "[$(date --iso-8601=seconds)] START ${VARIANT}" | tee "${STATUS_DIR}/status.txt"

"${PYTHON}" train.py \
    "experiment=${EXPERIMENT}" \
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
    train.resume_from_checkpoint=null \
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
    "logs.prefix=logs/train/${RUN_NAME}/llama-s/0" \
    2>&1 | tee "${STATUS_DIR}/train.log"

RUN_DIR="$(
    find "${PREFIX}/runs" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' \
    | sort -n | tail -n 1 | cut -d' ' -f2-
)"
if [[ -z "${RUN_DIR}" ]]; then
    echo "ERROR: no Hydra run directory found for ${VARIANT}." >&2
    exit 1
fi

"${PYTHON}" "${VALIDATOR}" \
    --run-dir "${RUN_DIR}" \
    --variant "${VARIANT}" \
    --tokenizer-version "${TOKENIZER_VERSION}" \
    | tee "${STATUS_DIR}/validation.log"

printf '%s\n' "${RUN_DIR}/llama-s.ckpt" > "${STATUS_DIR}/best_checkpoint.txt"
echo "[$(date --iso-8601=seconds)] PASS ${VARIANT}: ${RUN_DIR}/llama-s.ckpt" \
    | tee -a "${STATUS_DIR}/status.txt"
