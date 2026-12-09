#!/usr/bin/env python3
"""Validate one completed four-epoch V6.1 representation-ablation run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf


EXPECTED_GLOBAL_STEP = 85_596
EXPECTED_VAL_EPOCHS = {0, 1, 2, 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--variant", required=True, choices=("R1", "R2", "R3", "R4"))
    parser.add_argument("--tokenizer-version", required=True)
    return parser.parse_args()


def scalar(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()
    return value


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    best_path = run_dir / "llama-s.ckpt"
    last_path = run_dir / "llama-s-last.ckpt"
    config_path = run_dir / ".hydra" / "config.yaml"
    metrics_path = run_dir / "csv_logs" / "version_0" / "metrics.csv"

    for path in (best_path, last_path, config_path, metrics_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    cfg = OmegaConf.load(config_path)
    checks = {
        "seed": int(cfg.seed) == 0,
        "scratch": not cfg.train.initialize_from_checkpoint
        and not cfg.train.resume_from_checkpoint
        and not cfg.model.pretrained_path,
        "batch_size": int(cfg.datamodule.batch_size) == 1,
        "accumulate_grad_batches": int(cfg.trainer.accumulate_grad_batches) == 8,
        "max_epochs": int(cfg.trainer.max_epochs) == 4,
        "max_steps": int(cfg.trainer.max_steps) == EXPECTED_GLOBAL_STEP,
        "full_validation": float(cfg.trainer.limit_val_batches) == 1.0,
        "no_truncation": cfg.datamodule.truncation_length is None
        and bool(cfg.datamodule.no_silent_truncate),
        "tokenizer_version": str(cfg.datamodule.serializer_version)
        == args.tokenizer_version,
        "adaptive_gc": bool(cfg.train.adaptive_gradient_checkpointing),
        "grammar_mask_disabled": not bool(cfg.train.grammar_mask),
    }

    with metrics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    val_rows = [row for row in rows if row.get("val/loss", "") not in ("", None)]
    val_epochs = {int(float(row["epoch"])) for row in val_rows}
    checks["four_epoch_validations"] = val_epochs == EXPECTED_VAL_EPOCHS

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    callbacks = checkpoint.get("callbacks", {})
    best_state = next(
        (
            state
            for key, state in callbacks.items()
            if "ModelCheckpoint" in str(key)
            and state.get("monitor") == "val/loss"
            and state.get("best_model_score") is not None
        ),
        None,
    )
    if best_state is None:
        raise RuntimeError("best val/loss ModelCheckpoint state is missing")
    best_score = float(scalar(best_state["best_model_score"]))
    best_epoch = int(checkpoint["epoch"])
    best_global_step = int(checkpoint["global_step"])

    last_checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
    last_global_step = int(last_checkpoint["global_step"])
    checks["training_completed"] = last_global_step == EXPECTED_GLOBAL_STEP
    checks["best_checkpoint_is_validated"] = (
        0 <= best_epoch <= 3
        and 0 < best_global_step <= EXPECTED_GLOBAL_STEP
        and best_score == best_score
    )

    manifest = {
        "status": "pass" if all(checks.values()) else "fail",
        "variant": args.variant,
        "run_dir": str(run_dir),
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_val_loss": best_score,
        "best_epoch_zero_based": best_epoch,
        "best_global_step": best_global_step,
        "last_global_step": last_global_step,
        "validation_epochs_zero_based": sorted(val_epochs),
        "checks": checks,
    }
    manifest_path = run_dir / "final_ablation_training_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if manifest["status"] != "pass":
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"final training validation failed: {failed}")


if __name__ == "__main__":
    main()
