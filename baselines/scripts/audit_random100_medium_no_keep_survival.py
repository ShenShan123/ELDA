#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch

from audit_full_design_logic_survival import (
    build_flow,
    generated_instances,
    output_cone,
    yosys_json,
    yosys_no_keep_opt_clean_json,
)


ROOT = Path("/path/to/eda_synthesis_baselines")
DEFAULT_EXPERIMENT = ROOT / (
    "results/source_net_v61/full_design_stitch/"
    "random100_medium_n1900_3500_strict_20260724"
)
METHODS = ("autograph", "g2pt", "digress", "v61")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def graph_path(design_dir: Path, method: str) -> Path:
    if method == "v61":
        return design_dir / "common_k1024/v61/hybrid_generated_replace_all.pt"
    return (
        design_dir
        / "common_k1024/baselines"
        / method
        / "hybrid_repaired_scaffold_all.pt"
    )


def wait_for_file(path: Path, timeout_seconds: int = 3600) -> None:
    deadline = time.time() + timeout_seconds
    while not path.is_file():
        if time.time() >= deadline:
            raise TimeoutError(f"timed out waiting for {path}")
        time.sleep(2)


def process_method(design: dict[str, Any], method: str) -> dict[str, Any]:
    design_dir = Path(design["design_dir"])
    out = design_dir / "survival" / method
    report_path = out / "no_keep_survival.json"
    if report_path.is_file():
        try:
            cached = json.loads(report_path.read_text(encoding="utf-8"))
            if cached.get("status") == "complete":
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    port_report_path = (
        design_dir / "openroad" / method / "backend_port_direction_repair.json"
    )
    wait_for_file(port_report_path)
    port_report = json.loads(port_report_path.read_text(encoding="utf-8"))
    top = str(port_report["old_top"])
    verilog = design_dir / "openroad" / method / "assembled.port_fixed.v"
    graph_file = graph_path(design_dir, method)
    try:
        pre = yosys_json(verilog, top, out / "pre.json")
        no_keep = yosys_no_keep_opt_clean_json(
            verilog,
            top,
            out / "no_keep_opt_clean.json",
        )
        graph = torch.load(graph_file, map_location="cpu", weights_only=False)
        generated_pre, partitions = generated_instances(graph, pre)
        generated_no_keep, _ = generated_instances(graph, no_keep)
        retained = generated_pre & generated_no_keep

        flow = build_flow(no_keep)
        inferred_cone, dependent_outputs, output_count = output_cone(flow)
        generated_state = generated_pre & flow["sequential"]
        inferred_observable_state = generated_state & inferred_cone
        partition_names = set(partitions.values())
        result = {
            "status": "complete",
            "sample_index": int(design["sample_index"]),
            "design_id": design["design_id"],
            "method": method,
            "generated_cells_inserted": len(generated_pre),
            "generated_cells_retained_exact_name": len(retained),
            "no_keep_exact_instance_retention": (
                len(retained) / len(generated_pre) if generated_pre else None
            ),
            "generated_state_cells": len(generated_state),
            "natural_output_lineage_available": False,
            "observable_state_rate": None,
            "inferred_port_observable_state_rate_diagnostic": (
                len(inferred_observable_state) / len(generated_state)
                if generated_state
                else None
            ),
            "inferred_port_output_dependency_ratio_diagnostic": (
                dependent_outputs / output_count if output_count else None
            ),
            "partition_count": len(partition_names),
            "definition": (
                "Exact u_<hybrid-node-id> instance-name retention after removing "
                "(* keep *) and running Yosys opt_clean -purge without technology remapping."
            ),
            "observability_caveat": (
                "Natural source-design output lineage is not preserved by full partition "
                "replacement. Inferred verification/export ports are diagnostic only and "
                "are not reported as observable-state rate."
            ),
            "paths": {
                "graph": str(graph_file),
                "verilog": str(verilog),
            },
        }
    except Exception as exc:
        result = {
            "status": "failed",
            "sample_index": int(design["sample_index"]),
            "design_id": design["design_id"],
            "method": method,
            "error": repr(exc),
        }
    write_json(report_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=100)
    args = parser.parse_args()

    experiment = json.loads(
        (args.experiment_root / "experiment_manifest.json").read_text(encoding="utf-8")
    )
    jobs = [
        (design, method)
        for design in experiment["designs"]
        if args.start_index <= int(design["sample_index"]) < args.end_index
        for method in METHODS
    ]
    complete = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_method, design, method): (design, method)
            for design, method in jobs
        }
        for future in as_completed(futures):
            result = future.result()
            if result["status"] == "complete":
                complete += 1
            else:
                failed += 1
            print(
                f"[survival] index={result['sample_index']:03d} "
                f"method={result['method']} status={result['status']} "
                f"complete={complete} failed={failed}",
                flush=True,
            )
    summary = {
        "job_count": len(jobs),
        "complete_count": complete,
        "failed_count": failed,
        "workers": args.workers,
        "start_index": args.start_index,
        "end_index": args.end_index,
    }
    write_json(args.experiment_root / "survival_queue_summary.json", summary)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
