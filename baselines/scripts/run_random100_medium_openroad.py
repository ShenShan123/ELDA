#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/eda_synthesis_baselines")
DEFAULT_EXPERIMENT = ROOT / (
    "results/source_net_v61/full_design_stitch/"
    "random100_medium_n1900_3500_strict_20260724"
)
ORFS = Path("/path/to/openroad/OpenROAD-flow-scripts/flow")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    method_dir = Path(job["port_report"]).parent
    status_path = method_dir / "openroad_status.json"
    if status_path.is_file():
        try:
            cached = json.loads(status_path.read_text(encoding="utf-8"))
            selected = cached.get("selected_attempt")
            current_tops = {str(row["top"]) for row in job["attempts"]}
            selected_gds = (
                Path(selected["gds"])
                if isinstance(selected, dict) and selected.get("gds")
                else None
            )
            if (
                cached.get("status") == "complete"
                and isinstance(selected, dict)
                and str(selected.get("top")) in current_tops
                and selected_gds is not None
                and selected_gds.is_file()
                and selected_gds.stat().st_size > 0
            ):
                return cached
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass
    started = time.time()
    attempt_results = []
    successful = None
    for attempt in job["attempts"]:
        top = str(attempt["top"])
        variant = str(attempt["flow_variant"])
        gds = ORFS / f"results/nangate45/{top}/{variant}/6_final.gds"
        log_path = Path(attempt["config"]).parent / "openroad.log"
        if gds.is_file() and gds.stat().st_size > 0:
            attempt_result = {
                **attempt,
                "status": "skipped_complete",
                "gds": str(gds),
                "gds_bytes": gds.stat().st_size,
            }
            attempt_results.append(attempt_result)
            successful = attempt_result
            break
        command = [
            "make",
            "-C",
            str(ORFS),
            f"DESIGN_CONFIG={attempt['config']}",
            f"FLOW_VARIANT={variant}",
        ]
        attempt_started = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            log.write("command=" + " ".join(command) + "\n")
            log.flush()
            completed = subprocess.run(
                command,
                env={
                    **os.environ,
                    "PATH": (
                        "/path/to/conda/envs/openroad/bin:"
                        + os.environ.get("PATH", "")
                    ),
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
        attempt_result = {
            **attempt,
            "status": (
                "complete"
                if completed.returncode == 0
                and gds.is_file()
                and gds.stat().st_size > 0
                else "failed"
            ),
            "returncode": completed.returncode,
            "elapsed_seconds": time.time() - attempt_started,
            "log": str(log_path),
            "gds": str(gds),
            "gds_bytes": gds.stat().st_size if gds.is_file() else 0,
        }
        attempt_results.append(attempt_result)
        if attempt_result["status"] == "complete":
            successful = attempt_result
            break
    result = {
        **job,
        "status": "complete" if successful is not None else "failed",
        "elapsed_seconds": time.time() - started,
        "selected_attempt": successful,
        "attempt_results": attempt_results,
    }
    write_json(status_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=100)
    parser.add_argument("--methods", default="autograph,g2pt,digress,v61")
    parser.add_argument(
        "--utilizations",
        default="",
        help="Optional comma-separated subset of prepared utilization attempts.",
    )
    args = parser.parse_args()

    payload = json.loads(
        (args.experiment_root / "openroad_jobs.json").read_text(encoding="utf-8")
    )
    methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    utilizations = {
        int(item.strip())
        for item in args.utilizations.split(",")
        if item.strip()
    }
    jobs = [
        job
        for job in payload["jobs"]
        if args.start_index <= int(job["sample_index"]) < args.end_index
        and str(job["method"]) in methods
    ]
    if utilizations:
        jobs = [
            {
                **job,
                "attempts": [
                    attempt
                    for attempt in job["attempts"]
                    if int(attempt["core_utilization"]) in utilizations
                ],
            }
            for job in jobs
        ]
        if any(not job["attempts"] for job in jobs):
            raise ValueError("requested utilization was not prepared for every job")
    complete = failed = 0
    print(f"[openroad] jobs={len(jobs)} workers={args.workers}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            if result["status"] in {"complete", "skipped_complete"}:
                complete += 1
            else:
                failed += 1
            print(
                f"[openroad] index={result['sample_index']:03d} "
                f"method={result['method']} status={result['status']} "
                f"complete={complete} failed={failed}",
                flush=True,
            )
    write_json(
        args.experiment_root / "openroad_queue_summary.json",
        {
            "job_count": len(jobs),
            "complete_count": complete,
            "failed_count": failed,
            "workers": args.workers,
        },
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
