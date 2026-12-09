#!/usr/bin/env python3
"""Evaluate Source-Net V6.1 attempts in the established V5 matched graph view."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


BASE = Path("/path/to/eda_synthesis_baselines")
PROJECTOR = BASE / "eval_bridge/final_tables/project_sourcenet_v5_output_completed_reference.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged-report", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--v5-root",
        default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW",
    )
    parser.add_argument("--graph-name", default="decoded_graph.pt")
    parser.add_argument("--expected-attempts", type=int, required=True)
    parser.add_argument("--reference-count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--reference-cache-dir",
        help="Existing V5 projected reference directory with the same count and seed.",
    )
    parser.add_argument("--method-name", default="Source-Net-V6.1-V5-matched-view")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_candidates(args: argparse.Namespace) -> list[dict[str, Any]]:
    report_path = Path(args.merged_report).resolve()
    merged = read_json(report_path)
    provenance = merged.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"merged report has no provenance map: {report_path}")

    indexed: dict[int, Path] = {}
    for raw_index, raw_report_path in provenance.items():
        index = int(raw_index)
        if index in indexed:
            raise ValueError(f"duplicate attempt index: {index}")
        indexed[index] = Path(raw_report_path).resolve()

    expected_indices = list(range(int(args.expected_attempts)))
    actual_indices = sorted(indexed)
    if actual_indices != expected_indices:
        missing = sorted(set(expected_indices) - set(actual_indices))
        extra = sorted(set(actual_indices) - set(expected_indices))
        raise ValueError(f"attempt index mismatch; missing={missing[:20]} extra={extra[:20]}")

    rows = []
    for index in expected_indices:
        attempt_report_path = indexed[index]
        if not attempt_report_path.is_file():
            raise FileNotFoundError(attempt_report_path)
        attempt_report = read_json(attempt_report_path)
        if int(attempt_report.get("attempt", -1)) != index:
            raise ValueError(f"attempt id mismatch in {attempt_report_path}")
        graph_path = attempt_report_path.parent / str(args.graph_name)
        if not graph_path.is_file():
            raise FileNotFoundError(graph_path)
        rows.append(
            {
                "attempt": index,
                "attempt_report": str(attempt_report_path),
                "graph_path": str(graph_path.resolve()),
                "graph_sha256": sha256(graph_path),
                "token_decode_valid": bool(attempt_report.get("token_decode_valid")),
                "strict_pass": bool(attempt_report.get("strict_pass")),
                "yosys_valid": bool(attempt_report.get("yosys_valid")),
            }
        )

    if int(merged.get("attempt_count", len(rows))) != len(rows):
        raise ValueError("merged attempt_count disagrees with provenance")
    return rows


def stage_candidates(rows: list[dict[str, Any]], stage_dir: Path, resume: bool) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    expected_names = {f"v61_{row['attempt']:04d}.pt" for row in rows}
    existing_names = {path.name for path in stage_dir.glob("*.pt")}
    unexpected = sorted(existing_names - expected_names)
    if unexpected:
        raise ValueError(f"staging directory contains unexpected PT files: {unexpected[:20]}")

    for row in rows:
        source = Path(row["graph_path"])
        target = stage_dir / f"v61_{row['attempt']:04d}.pt"
        if target.exists() or target.is_symlink():
            if not resume:
                raise FileExistsError(f"{target} exists; use --resume after provenance verification")
            if target.resolve() != source.resolve():
                raise ValueError(f"staged link target changed: {target}")
            continue
        os.symlink(source, target)


def install_reference_cache(cache: Path, projected_dir: Path) -> None:
    if not cache.is_dir():
        raise FileNotFoundError(cache)
    target = projected_dir / "reference_v5_output_completed"
    if target.exists() or target.is_symlink():
        if target.resolve() != cache.resolve():
            raise ValueError(f"reference cache mismatch: {target}")
        return
    os.symlink(cache.resolve(), target)


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir).resolve()
    stage_dir = out / "generated_input"
    projected_dir = out / "projected_symmetric_v5_codec"
    metrics_path = out / "distribution_metrics.json"
    audit_path = out / "evaluation_manifest.json"

    rows = collect_candidates(args)
    current_sources = [row["graph_path"] for row in rows]
    if audit_path.exists():
        if not args.resume:
            raise FileExistsError(f"{audit_path} exists; use --resume")
        previous = read_json(audit_path)
        previous_sources = [row["graph_path"] for row in previous.get("candidate_rows", [])]
        if previous_sources != current_sources:
            raise ValueError("candidate provenance changed since the previous evaluation")

    stage_candidates(rows, stage_dir, bool(args.resume))
    projected_dir.mkdir(parents=True, exist_ok=True)
    if args.reference_cache_dir:
        install_reference_cache(Path(args.reference_cache_dir).resolve(), projected_dir)

    command = [
        sys.executable,
        str(PROJECTOR),
        "--v5-root",
        str(Path(args.v5_root).resolve()),
        "--generated-dir",
        str(stage_dir),
        "--out-dir",
        str(projected_dir),
        "--split",
        str(args.split),
        "--max-length",
        str(args.max_length),
        "--reference-count",
        str(args.reference_count),
        "--seed",
        str(args.seed),
        "--retokenize-generated",
        "--method-name",
        str(args.method_name),
        "--output-json",
        str(metrics_path),
    ]
    if args.resume:
        command.append("--resume")
    subprocess.run(command, check=True)

    metrics = read_json(metrics_path)
    projected_candidates = sorted(
        (projected_dir / "generated_v5_output_completed").glob("*.pt")
    )
    if len(projected_candidates) != int(args.expected_attempts):
        raise RuntimeError(
            f"projected candidate count {len(projected_candidates)} "
            f"!= expected {args.expected_attempts}"
        )
    if int(metrics.get("generated_graph_count", -1)) != int(args.expected_attempts):
        raise RuntimeError("metric generated_graph_count does not match expected attempts")
    if int(metrics.get("reference_sample_count", -1)) != int(args.reference_count):
        raise RuntimeError("metric reference_sample_count does not match requested reference count")
    if metrics.get("comparison_view") != "Source-Net V5 decoded + canonical output-completed":
        raise RuntimeError("projector reported an unexpected comparison view")

    audit = {
        "schema_version": "sourcenet_v61_v5_matched_view_v1",
        "method_name": args.method_name,
        "all_attempts_retained": True,
        "retry_used": False,
        "filtering_used": False,
        "candidate_replacement_used": False,
        "candidate_codec": "V5 tokenize -> decode -> canonical output completion",
        "reference_codec": "V5 tokenize -> decode -> canonical output completion",
        "merged_report": str(Path(args.merged_report).resolve()),
        "v5_root": str(Path(args.v5_root).resolve()),
        "split": args.split,
        "seed": int(args.seed),
        "max_length": int(args.max_length),
        "expected_attempts": int(args.expected_attempts),
        "candidate_count": len(rows),
        "reference_count": int(args.reference_count),
        "validity_counts": {
            key: sum(bool(row[key]) for row in rows)
            for key in ("token_decode_valid", "strict_pass", "yosys_valid")
        },
        "candidate_rows": rows,
        "projector_command": command,
        "projection_manifest": str(projected_dir / "projection_manifest.json"),
        "metrics": str(metrics_path),
    }
    write_json(audit_path, audit)
    print(
        json.dumps(
            {
                "metrics": str(metrics_path),
                "candidate_count": len(rows),
                "reference_count": int(args.reference_count),
                "node_count_W1": metrics.get("node_count_W1"),
                "edge_count_W1": metrics.get("edge_count_W1"),
                "edge_density_W1": metrics.get("edge_density_W1"),
                "avg_degree_W1": metrics.get("avg_degree_W1"),
                "degree_hist_TV": metrics.get("degree_hist_TV"),
                "generated_unique_ratio": metrics.get("generated_unique_ratio"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
