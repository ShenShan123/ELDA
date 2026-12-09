#!/usr/bin/env bash
set -euo pipefail

# Final V6.1 representation ablation training.
# Physical GPU 1 only; R1 -> R2 -> R3 -> R4, strictly serial.
# All variants train from scratch for the same four clean-split passes.

AUTOGRAPH_ROOT=/path/to/ELDA
PYTHON=/path/to/conda/envs/autograph/bin/python
VALIDATOR=/path/to/eda_synthesis_baselines/scripts/validate_v61_final_ablation_training.py
QUEUE_ROOT=/path/to/eda_synthesis_baselines/results/source_net_v61/final_representation_ablation_training

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${QUEUE_ROOT}"
cd "${AUTOGRAPH_ROOT}"

if ! nvidia-smi -i 1 >/dev/null 2>&1; then
    echo "ERROR: physical GPU 1 is unavailable; no training was started." >&2
    exit 1
fi

run_variant() {
    local variant="$1"
    local experiment="$2"
    local tokenizer_version="$3"
    local run_name="V61_FINAL_${variant}_4epoch_scratch_adaptive_gc_bs1"
    local prefix="${AUTOGRAPH_ROOT}/logs/train/${run_name}/llama-s/0"
    local status_dir="${QUEUE_ROOT}/${variant}"
    local train_log="${status_dir}/train.log"

    mkdir -p "${status_dir}"

    if find "${prefix}/runs" -mindepth 2 -maxdepth 2 \
        -name final_ablation_training_manifest.json -print -quit 2>/dev/null \
        | grep -q .; then
        echo "ERROR: ${variant} already has a validated final run under ${prefix}." >&2
        echo "Set a new run name deliberately instead of silently duplicating it." >&2
        exit 1
    fi

    echo "[$(date --iso-8601=seconds)] START ${variant}: ${experiment}" | tee "${status_dir}/status.txt"

    "${PYTHON}" train.py \
        "experiment=${experiment}" \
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
        "logs.prefix=logs/train/${run_name}/llama-s/0" \
        2>&1 | tee "${train_log}"

    local run_dir
    run_dir="$(
        find "${prefix}/runs" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' \
        | sort -n | tail -n 1 | cut -d' ' -f2-
    )"
    if [[ -z "${run_dir}" ]]; then
        echo "ERROR: no Hydra run directory found for ${variant}." >&2
        exit 1
    fi

    "${PYTHON}" "${VALIDATOR}" \
        --run-dir "${run_dir}" \
        --variant "${variant}" \
        --tokenizer-version "${tokenizer_version}" \
        | tee "${status_dir}/validation.log"

    printf '%s\n' "${run_dir}/llama-s.ckpt" > "${status_dir}/best_checkpoint.txt"
    echo "[$(date --iso-8601=seconds)] PASS ${variant}: ${run_dir}/llama-s.ckpt" \
        | tee -a "${status_dir}/status.txt"
}

run_variant R1 circuit_source_net_v61_r1_no_boundary_identity \
    source_net_v6_1_r1_no_boundary_identity_v1
run_variant R2 circuit_source_net_v61_r2_no_per_source_budget \
    source_net_v6_1_r2_no_per_source_budget_v1
run_variant R3 circuit_source_net_v61_r3_no_full_load_assignment \
    source_net_v6_1_r3_no_full_load_assignment_v1
run_variant R4 circuit_source_net_v61_r4_cell_level_demand \
    source_net_v6_1_r4_cell_level_demand_v1

echo "[$(date --iso-8601=seconds)] ALL PASS: R1-R4 final training complete." \
    | tee "${QUEUE_ROOT}/complete.txt"
