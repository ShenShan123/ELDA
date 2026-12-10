"""Durable local supervisor for the explicitly authorized GPU follow-up."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE / "run_20261027_p1_capacity_gpu"
PYTHON = "/path/to/conda/envs/autograph/bin/python"


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    requests = read(ROOT / "profile/all_requests.json")
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 3.8))
    x = [r["cell_count"] for r in requests]
    axs[0].scatter(x, [r["generation_seconds"] for r in requests], label="End-to-end free generation", s=23)
    axs[0].scatter(x, [r["model_forward_GPU_event_seconds"] for r in requests], label="Forward CUDA events", s=20)
    axs[0].set(xlabel="Actual cells", ylabel="Seconds", title="Shared A100; batch 1")
    axs[0].legend(fontsize=7)
    axs[1].scatter(x, [r["CSM_paired_trace_incremental_seconds"] for r in requests], s=23)
    axs[1].axhline(0, color="grey", lw=.7)
    axs[1].set(xlabel="Actual cells", ylabel="With minus without CSM (s)", title="Paired fixed-trace replay")
    axs[2].scatter(x, [r["GPU_peak_allocated_bytes"] / 2**30 for r in requests], label="GPU allocated", s=23)
    axs[2].scatter(x, [r["GPU_peak_reserved_bytes"] / 2**30 for r in requests], label="GPU reserved", s=20)
    axs[2].set(xlabel="Actual cells", ylabel="GiB", title="Generation peak; includes model/KV")
    axs[2].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"): fig.savefig(ROOT / f"profile/generation_costs.{ext}", dpi=180)
    plt.close(fig)
    trace = read(ROOT / "small/training_trace.json")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot([r["targets_seen"] / 1e6 for r in trace], [r["validation_NLL"] for r in trace], marker=".")
    selected = min(trace, key=lambda r: r["validation_NLL"])
    ax.scatter([selected["targets_seen"] / 1e6], [selected["validation_NLL"]], marker="*", s=100, label="Validation-selected checkpoint")
    ax.set(xlabel="Training target tokens seen (millions)", ylabel="Validation token NLL", yscale="log",
        title="ELDA-small: one fixed training seed")
    ax.legend(fontsize=8);fig.tight_layout()
    for ext in ("pdf", "png"):fig.savefig(ROOT / f"small/training_curve.{ext}", dpi=180)
    plt.close(fig)


def watch():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", MPLCONFIGDIR="/tmp/elda_rebuttal_mpl")
    with (ROOT / "pipeline.log").open("a") as log:
        child = subprocess.Popen([PYTHON, "-u", str(HERE / "elda_gpu_p1_capacity.py"), "pipeline"],
            cwd=str(HERE.parents[2]), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        while child.poll() is None:
            stages = {}
            for part in ("small", "profile"):
                path = ROOT / part / "STATUS.json"
                if path.exists():
                    try: stages[part] = read(path)
                    except json.JSONDecodeError: pass
            write(ROOT / "JOB_STATUS.json", {"stage": "running", "updated_utc": stamp(),
                "supervisor_pid": os.getpid(), "pipeline_pid": child.pid, "progress": stages})
            time.sleep(30)
    if child.returncode:
        write(ROOT / "JOB_STATUS.json", {"stage": "failed", "updated_utc": stamp(), "exit_code": child.returncode,
            "log": str(ROOT / "pipeline.log"), "reason": "Pipeline stopped; preserve all artifacts, no automatic sample retry or configuration change"})
        return
    try:
        checks = {"capacity_audit": read(ROOT / "evaluation/audit.json")["passed"],
            "profile_audit": read(ROOT / "profile/audit.json")["passed"],
            "30_profile_requests": len(read(ROOT / "profile/all_requests.json")) == 30,
            "256_small_attempts": len(read(ROOT / "small/all_attempts.json")) == 256,
            "source_protocol_unchanged": hashlib.sha256((ROOT / "frozen_protocol.json").read_bytes()).hexdigest() == read(ROOT / "JOB.json")["protocol_sha256"]}
        assert all(checks.values()), checks
        plots()
        write(ROOT / "DELIVERY_CHECKS.json", {"passed": True, "created_utc": stamp(), "checks": checks,
            "plots_generated": True, "plots_visually_reviewed": False,
            "scope": "Shared-device runtime, one small-model seed, unmatched historical training exposure; all outcomes retained"})
        write(ROOT / "JOB_STATUS.json", {"stage": "complete", "updated_utc": stamp(), "checks": checks})
    except Exception as exc:
        write(ROOT / "JOB_STATUS.json", {"stage": "delivery_check_failed", "updated_utc": stamp(), "error": repr(exc)})


def launch():
    marker = ROOT / "JOB.json"
    if marker.exists():
        raise RuntimeError("Job already launched; inspect saved status before any manual recovery")
    with (ROOT / "supervisor.log").open("a") as log:
        child = subprocess.Popen([PYTHON, "-u", str(Path(__file__)), "watch"],
            start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    entry = {"created_utc": stamp(), "supervisor_pid": child.pid, "GPU_physical_index": 0,
        "protocol_sha256": hashlib.sha256((ROOT / "frozen_protocol.json").read_bytes()).hexdigest(),
        "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "entrypoint": str(HERE / "elda_gpu_p1_capacity.py"), "CPU_branch": "Preserved separately; no GPU results overwrite original archives"}
    write(marker, entry)
    print(json.dumps(entry, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser();p.add_argument("action", choices=("launch", "watch"))
    args = p.parse_args();globals()[args.action]()
