#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/eda_synthesis_baselines")
DEFAULT_EXPERIMENT = ROOT / (
    "results/source_net_v61/full_design_stitch/"
    "random100_medium_n1900_3500_strict_20260724"
)
PYTHON = Path("/path/to/conda/envs/autograph/bin/python")
V61_CANDIDATES = ROOT / (
    "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts"
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def valid_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return True


def run_step(name: str, command: list[str], log_path: Path, expected: Path) -> dict[str, Any]:
    if valid_json(expected):
        return {"name": name, "status": "skipped_complete", "expected": str(expected)}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("command=" + " ".join(command) + "\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env={
                **os.environ,
                "PYTHONPATH": f"/path/to/ELDA:{ROOT / 'scripts'}",
                "PYTHONUNBUFFERED": "1",
            },
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    status = "complete" if completed.returncode == 0 and valid_json(expected) else "failed"
    result = {
        "name": name,
        "status": status,
        "returncode": completed.returncode,
        "elapsed_seconds": time.time() - started,
        "log": str(log_path),
        "expected": str(expected),
    }
    if status == "failed":
        raise RuntimeError(json.dumps(result, sort_keys=True))
    return result


def process_design(row: dict[str, Any]) -> dict[str, Any]:
    design_dir = Path(row["design_dir"])
    manifest = Path(row["manifest"])
    selection = Path(row["selection_manifest"])
    logs = design_dir / "logs"
    v61_out = design_dir / "common_k1024/v61"
    baseline_out = design_dir / "common_k1024/baselines"
    final_out = design_dir / "final_table"
    status_path = design_dir / "assembly_status.json"
    result: dict[str, Any] = {
        "sample_index": int(row["sample_index"]),
        "design_id": str(row["design_id"]),
        "manifest": str(manifest),
        "selection_manifest": str(selection),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "steps": [],
    }
    try:
        result["steps"].append(
            run_step(
                "v61_native_scaffold_replacement",
                [
                    str(PYTHON),
                    str(ROOT / "scripts/scaffold_replace_v61_generated_all.py"),
                    "--manifest",
                    str(manifest),
                    "--replacement-root",
                    str(V61_CANDIDATES),
                    "--partition-ids",
                    "all",
                    "--out-dir",
                    str(v61_out),
                    "--selection-manifest",
                    str(selection),
                    "--selection-model",
                    "v61",
                    "--source-metadata-mode",
                    "contract",
                    "--extra-boundary-policy",
                    "merge_constrained",
                    "--missing-boundary-policy",
                    "one_to_many_adapter",
                    "--boundary-matching-policy",
                    "endpoint",
                ],
                logs / "v61_replacement.log",
                v61_out / "scaffold_generated_replace_all_report.json",
            )
        )
        result["steps"].append(
            run_step(
                "generic_baseline_deterministic_replacement",
                [
                    str(PYTHON),
                    str(ROOT / "scripts/scaffold_replace_baseline_repaired_all.py"),
                    "--manifest",
                    str(manifest),
                    "--models",
                    "autograph,g2pt,digress",
                    "--out-dir",
                    str(baseline_out),
                    "--selection-manifest",
                    str(selection),
                    "--source-metadata-mode",
                    "contract",
                    "--extra-boundary-policy",
                    "merge_constrained",
                    "--missing-boundary-policy",
                    "one_to_many_adapter",
                ],
                logs / "baseline_replacement.log",
                baseline_out / "baseline_repaired_scaffold_summary.json",
            )
        )
        result["steps"].append(
            run_step(
                "common_materialization_and_yosys",
                [
                    str(PYTHON),
                    str(ROOT / "scripts/evaluate_constrained_scaffold_comparison.py"),
                    "--manifest",
                    str(manifest),
                    "--selection-manifest",
                    str(selection),
                    "--v61-root",
                    str(v61_out),
                    "--baseline-root",
                    str(baseline_out),
                    "--out-dir",
                    str(final_out),
                ],
                logs / "materialize_yosys.log",
                final_out / "constrained_scaffold_comparison.json",
            )
        )
        result["status"] = "complete"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = repr(exc)
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_json(status_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=100)
    parser.add_argument("--wait-seconds", type=int, default=10)
    args = parser.parse_args()

    experiment_path = args.experiment_root / "experiment_manifest.json"
    while not experiment_path.is_file():
        print(f"[assembly] waiting for {experiment_path}", flush=True)
        time.sleep(args.wait_seconds)
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    rows = [
        row
        for row in experiment["designs"]
        if args.start_index <= int(row["sample_index"]) < args.end_index
    ]
    print(f"[assembly] designs={len(rows)} workers={args.workers}", flush=True)
    completed = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_design, row): row for row in rows}
        for future in as_completed(futures):
            result = future.result()
            if result["status"] == "complete":
                completed += 1
            else:
                failed += 1
            print(
                f"[assembly] index={result['sample_index']:03d} "
                f"design={result['design_id']} status={result['status']} "
                f"completed={completed} failed={failed}",
                flush=True,
            )
    summary = {
        "design_count": len(rows),
        "complete_count": completed,
        "failed_count": failed,
        "workers": args.workers,
        "start_index": args.start_index,
        "end_index": args.end_index,
    }
    write_json(args.experiment_root / "assembly_queue_summary.json", summary)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
