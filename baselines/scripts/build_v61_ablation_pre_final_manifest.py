#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import torch


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
OUT = (
    BASE / "results/source_net_v61/ablation_screening_pre_final/"
    "pre_final_manifest.json"
)
RUNS = {
    "R1": Path(
        "/path/to/ELDA/logs/train/V61_R1_6000_SCREEN/"
        "llama-s/0/runs/2026-06-30_16-09-48"
    ),
    "R2": Path(
        "/path/to/ELDA/logs/train/V61_R2_6000_SCREEN_CLEAN/"
        "llama-s/0/runs/2026-06-30_18-13-35"
    ),
    "R3": Path(
        "/path/to/ELDA/logs/train/V61_R3_6000_SCREEN/"
        "llama-s/0/runs/2026-06-30_21-46-41"
    ),
    "R4": Path(
        "/path/to/ELDA/logs/train/V61_R4_6000_SCREEN_RETRY/"
        "llama-s/0/runs/2026-07-01_10-10-14"
    ),
}


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=AUTOGRAPH, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def main() -> None:
    variants = {}
    for variant, run in RUNS.items():
        checkpoint = run / "llama-s-last.ckpt"
        config = run / "csv_logs/version_0/hparams.yaml"
        reproducibility = run / "reproducibility_manifest.json"
        variants[variant] = {
            "screening_status": (
                "complete" if checkpoint.is_file() else "missing_checkpoint"
            ),
            "optimizer_steps": 6000,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "config": str(config),
            "config_sha256": sha256(config),
            "training_manifest": str(reproducibility),
            "training_manifest_sha256": sha256(reproducibility),
            "full_val_report": str(
                OUT.parent / variant / "full_val/full_val_audit.json"
            ),
            "free_run_report": str(
                OUT.parent / variant / "free_run/generation_report.json"
            ),
        }
    payload = {
        "status": "pre_final_preparation",
        "final_r0_checkpoint_required": False,
        "freeze_id": "v61_ablation_pre_final_20260701",
        "attempt_protocol": {
            "seed": 20260629,
            "indices": list(range(1024)),
            "n32_indices": list(range(32)),
            "n128_indices": list(range(128)),
            "top_k": 20,
            "temperature": 1.0,
            "max_length": 24576,
            "grammar_mode": "v61_d0_full",
            "repair": False,
            "resample_failed_attempts": False,
            "generated_attempt_count_is_denominator": True,
        },
        "resume_smoke": {
            "status": "pass",
            "from_global_step": 46000,
            "to_global_step": 46002,
            "log": (
                "/path/to/ELDA/logs/train/"
                "V61_R0_RESUME_SMOKE_STEP46000_TO46002_FIXED.log"
            ),
        },
        "grammar_replay": {
            "status": "pass",
            "samples_per_variant": 128,
            "report": str(
                BASE / "results/source_net_v61/ablation_variant_preflight/"
                "variant_grammar_replay_n128.json"
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "code": {
            "git_commit": git_value("rev-parse", "HEAD"),
            "git_status_sha256": hashlib.sha256(
                (git_value("status", "--porcelain=v1") or "").encode()
            ).hexdigest(),
            "variant_grammar_sha256": sha256(
                AUTOGRAPH / "autograph/models/seq_models.py"
            ),
            "free_run_script_sha256": sha256(
                BASE / "scripts/run_sourcenet_v61_free_run_pilot.py"
            ),
            "full_val_script_sha256": sha256(
                BASE / "scripts/validate_sourcenet_v61_checkpoint.py"
            ),
            "queue_script_sha256": sha256(
                BASE / "scripts/run_v61_ablation_pre_final_queue.sh"
            ),
        },
        "variants": variants,
        "remaining_after_this_manifest": [
            "R1-R4 full validation on an available non-GPU1 device",
            "R1-R4 n=32 then n=128 constrained free-run/Yosys gate",
            "final R0 checkpoint freeze and final R/D runs",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
