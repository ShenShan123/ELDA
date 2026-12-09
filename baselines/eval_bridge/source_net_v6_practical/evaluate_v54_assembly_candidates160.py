#!/usr/bin/env python3
"""Stage and summarize the V5.4/F1.6 160 assembly-selected candidates.

This is an adapter, not a raw-generation evaluator.  The historical V5.4 table
contains five assembly-success contexts, each with 32 strict-selected partition
candidates.  Their per-candidate records live in different CSVs and use slightly
different path columns.  This script normalizes them into one manifest and
stages the generated PyG graphs for the common graph-distribution evaluator.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any


AUTOGRAPH_ROOT = Path("/path/to/ELDA")


DEFAULT_SOURCES: list[dict[str, str]] = [
    {
        "class_name": "hub_fanout_heavy",
        "source_context": "verilog_ethernet_udp_core__area1",
        "csv": "/path/to/ELDA/logs/source_net_v5_prepare/source_net_v5_4f_skeleton_class_coverage_assembly_benchmark_20260609_final/v54f_verilog_k32_candidate_pool.csv",
    },
    {
        "class_name": "sparse_large_design",
        "source_context": "iccad2015_unit09_in1__area1",
        "csv": "/path/to/ELDA/logs/source_net_v5_prepare/source_net_v5_multidesign_replication_20260601_1450/iccad2015_unit09_in1__area1_targeted_completion_cuda1/k32_accepted_export_rows.csv",
    },
    {
        "class_name": "boundary_heavy_mixed",
        "source_context": "iccad2017_unit19_F",
        "csv": "/path/to/ELDA/logs/source_net_v5_prepare/source_net_v5_4f1_5_2_controlled_k32_assembly_handoff_repair_20260616_final/v54f1_5_2_boundary_k32_candidate_pool_backfilled.csv",
    },
    {
        "class_name": "medium_density_mixed",
        "source_context": "dynamic_node",
        "csv": "/path/to/ELDA/logs/source_net_v5_prepare/source_net_v5_4f1_5_3_medium_single_context_k32_selection_repair_20260616_final/v54f1_5_3_medium_dynamic_node_k32_selection.csv",
    },
    {
        "class_name": "low_density_chain_like",
        "source_context": "fir",
        "csv": "/path/to/ELDA/logs/source_net_v5_prepare/source_net_v5_4f1_6_low_density_chain_like_long_sequence_repair_20260617_final/v54f1_6_low_committed_candidates.csv",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="/path/to/eda_synthesis_baselines/results/source_net_v6_practical/v54_assembly_candidates160_eval",
    )
    parser.add_argument("--copy", action="store_true", help="copy PT files instead of symlinking")
    return parser.parse_args()


def truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "pass", "passed"}


def resolve_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return path
    return AUTOGRAPH_ROOT / path


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def choose_graph_path(row: dict[str, str]) -> Path | None:
    # Prefer completed graphs because the assembly-selected pools often rely on
    # output-net completion/wrapper repair.  Keep raw graph_path in the manifest.
    for key in ("output_completed_graph_path", "graph_path", "candidate_graph_path"):
        path = resolve_path(row.get(key))
        if path is not None:
            return path
    return None


def row_bool(row: dict[str, str], *keys: str) -> bool | None:
    for key in keys:
        if key in row and str(row.get(key, "")).strip() != "":
            return truthy(row.get(key))
    return None


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    graph_dir = out_dir / "generated_graphs"
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    staged_rows: list[dict[str, Any]] = []
    summary_by_class: dict[str, dict[str, Any]] = {}

    for source in DEFAULT_SOURCES:
        csv_path = Path(source["csv"])
        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        class_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            graph_path = choose_graph_path(row)
            source_path = resolve_path(row.get("source_path"))
            staged_name = f"{idx:03d}__{safe_name(source['class_name'])}__{safe_name(source['source_context'])}.pt"
            staged_path = graph_dir / staged_name
            graph_exists = graph_path.exists() if graph_path else False
            if graph_exists:
                if staged_path.exists() or staged_path.is_symlink():
                    staged_path.unlink()
                if args.copy:
                    shutil.copy2(graph_path, staged_path)
                else:
                    os.symlink(graph_path, staged_path)
            record: dict[str, Any] = {
                "candidate_global_index": len(staged_rows),
                "candidate_local_index": idx,
                "class_name": source["class_name"],
                "source_context": source["source_context"],
                "candidate_csv": str(csv_path),
                "graph_path": str(resolve_path(row.get("graph_path"))) if row.get("graph_path") else "",
                "output_completed_graph_path": str(resolve_path(row.get("output_completed_graph_path"))) if row.get("output_completed_graph_path") else "",
                "chosen_graph_path": str(graph_path) if graph_path else "",
                "chosen_graph_exists": graph_exists,
                "staged_graph_path": str(staged_path) if graph_exists else "",
                "source_path": str(source_path) if source_path else "",
                "source_exists": source_path.exists() if source_path else False,
                "strict_pass": row_bool(row, "strict_pass"),
                "yosys_valid": row_bool(row, "yosys_valid"),
                "yosys_read_pass": row_bool(row, "yosys_read_pass", "yosys_read"),
                "yosys_check_pass": row_bool(row, "yosys_check_pass", "yosys_check"),
                "yosys_synth_pass": row_bool(row, "yosys_synth_pass", "yosys_synth"),
                "input_pool_connections": row.get("input_pool_connections", ""),
                "missing_required_input_count": row.get("missing_required_input_count", ""),
                "duplicate_sink_count": row.get("duplicate_sink_count", ""),
                "endpoint_collision": row.get("endpoint_collision", ""),
                "invalid_pin_count": row.get("invalid_pin_count", ""),
                "invalid_cell_pin_count": row.get("invalid_cell_pin_count", ""),
                "invalid_sink_pin_count": row.get("invalid_sink_pin_count", ""),
                "invalid_src_pin_count": row.get("invalid_src_pin_count", ""),
            }
            staged_rows.append(record)
            class_rows.append(record)
        summary_by_class[source["class_name"]] = {
            "source_context": source["source_context"],
            "candidate_csv": str(csv_path),
            "row_count": len(class_rows),
            "chosen_graph_exists_count": sum(1 for r in class_rows if r["chosen_graph_exists"]),
            "source_exists_count": sum(1 for r in class_rows if r["source_exists"]),
            "strict_pass_count": sum(1 for r in class_rows if r["strict_pass"] is True),
            "yosys_valid_count": sum(1 for r in class_rows if r["yosys_valid"] is True),
            "yosys_check_pass_count": sum(1 for r in class_rows if r["yosys_check_pass"] is True),
            "yosys_synth_pass_count": sum(1 for r in class_rows if r["yosys_synth_pass"] is True),
        }

    fieldnames = list(staged_rows[0].keys()) if staged_rows else []
    manifest_csv = out_dir / "assembly_candidates160_manifest.csv"
    with manifest_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(staged_rows)

    report = {
        "evaluation_scope": "v54_f16_assembly_selected_candidates",
        "raw_generation": False,
        "selection_mode": "strict_selected_controlled_recovery",
        "assembly_used": True,
        "repair_or_completion_used": True,
        "candidate_count": len(staged_rows),
        "staged_graph_count": sum(1 for r in staged_rows if r["chosen_graph_exists"]),
        "source_graph_count": sum(1 for r in staged_rows if r["source_exists"]),
        "classes": summary_by_class,
        "manifest_csv": str(manifest_csv),
        "generated_graph_dir": str(graph_dir),
        "generated_pt_glob": "*.pt",
        "notes": [
            "These are not raw no-repair samples.",
            "The staged graph prefers output_completed_graph_path where available.",
            "Run common graph distribution metrics against generated_graph_dir for structural distribution evaluation.",
        ],
    }
    (out_dir / "assembly_candidates160_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
