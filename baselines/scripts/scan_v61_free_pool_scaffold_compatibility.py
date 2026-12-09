#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch


DEFAULT_MANIFEST_ROOT = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/manifests"
)
DEFAULT_ATTEMPT_ROOT = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/"
    "topology_safe_mask_n1024_best7epoch/attempts"
)


def load_manifest_summary(path_text: str) -> dict[str, Any] | None:
    path = Path(path_text)
    try:
        manifest = torch.load(path, map_location="cpu", weights_only=False)
        records = manifest.get("partition_records", [])
        return {
            "design_id": str(manifest.get("design_id", path.stem)),
            "manifest": str(path),
            "source_graph_path": str(manifest.get("source_graph_path", "")),
            "split": str(manifest.get("split", "")),
            "source_num_nodes": int(manifest.get("source_num_nodes", 0)),
            "targets": [
                {
                    "partition_id": int(row["partition_id"]),
                    "cell_count": len(row.get("original_gate_node_ids", [])),
                    "boundary_count": len(row.get("boundary_records", [])),
                }
                for row in records
            ],
        }
    except Exception as exc:
        return {"manifest": str(path), "error": repr(exc)}


def candidate_rows(root: Path) -> list[dict[str, int]]:
    rows = []
    for index, path in enumerate(sorted(root.glob("attempt_*/payload.json"))):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "candidate_index": index,
            "cell_count": len(payload.get("cells", [])),
            "boundary_count": sum(
                row.get("source_kind") == "BOUNDARY_SOURCE"
                for row in payload.get("sources", [])
            ),
        })
    return rows


def pair_score(candidate: dict[str, int], target: dict[str, int]) -> float:
    return (
        abs(candidate["cell_count"] - target["cell_count"]) / max(target["cell_count"], 1)
        + abs(candidate["boundary_count"] - target["boundary_count"]) / max(target["boundary_count"], 1)
    )


def match_design(summary: dict[str, Any], candidates: list[dict[str, int]]) -> dict[str, Any]:
    targets = list(summary["targets"])
    used: set[int] = set()
    selected = []
    for target in sorted(targets, key=lambda row: (-row["boundary_count"], -row["cell_count"])):
        candidate = min(
            (row for row in candidates if row["candidate_index"] not in used),
            key=lambda row: (pair_score(row, target), row["candidate_index"]),
        )
        used.add(candidate["candidate_index"])
        selected.append({
            "partition_id": target["partition_id"],
            "target_cell_count": target["cell_count"],
            "target_boundary_count": target["boundary_count"],
            "candidate_index": candidate["candidate_index"],
            "candidate_cell_count": candidate["cell_count"],
            "candidate_boundary_count": candidate["boundary_count"],
            "score": pair_score(candidate, target),
        })
    selected.sort(key=lambda row: row["partition_id"])
    count = len(selected)
    boundary_abs = sum(abs(row["candidate_boundary_count"] - row["target_boundary_count"]) for row in selected)
    cell_abs = sum(abs(row["candidate_cell_count"] - row["target_cell_count"]) for row in selected)
    return {
        **{key: value for key, value in summary.items() if key != "targets"},
        "partition_count": count,
        "target_cell_mean": sum(row["target_cell_count"] for row in selected) / count,
        "target_boundary_mean": sum(row["target_boundary_count"] for row in selected) / count,
        "target_boundary_min": min(row["target_boundary_count"] for row in selected),
        "target_boundary_max": max(row["target_boundary_count"] for row in selected),
        "match_score_mean": sum(row["score"] for row in selected) / count,
        "boundary_abs_mismatch_total": boundary_abs,
        "boundary_abs_mismatch_per_partition": boundary_abs / count,
        "cell_abs_mismatch_per_partition": cell_abs / count,
        "selected": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-metric V6.1 free-pool scaffold compatibility scan.")
    parser.add_argument("--manifest-root", default=str(DEFAULT_MANIFEST_ROOT))
    parser.add_argument("--attempt-root", default=str(DEFAULT_ATTEMPT_ROOT))
    parser.add_argument("--split", default="test")
    parser.add_argument("--min-nodes", type=int, default=1500)
    parser.add_argument("--max-nodes", type=int, default=10000)
    parser.add_argument("--min-partitions", type=int, default=1)
    parser.add_argument("--max-partitions", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    candidates = candidate_rows(Path(args.attempt_root))
    paths = [str(path) for path in sorted(Path(args.manifest_root).glob("*.pt"))]
    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        summaries = list(pool.map(load_manifest_summary, paths, chunksize=4))
    failures = [row for row in summaries if row is not None and "error" in row]
    eligible = [
        row for row in summaries
        if row is not None
        and "error" not in row
        and row["split"] == args.split
        and int(args.min_nodes) <= row["source_num_nodes"] <= int(args.max_nodes)
        and int(args.min_partitions) <= len(row["targets"]) <= int(args.max_partitions)
        and row["targets"]
        and len(row["targets"]) <= len(candidates)
    ]
    rows = [match_design(row, candidates) for row in eligible]
    rows.sort(key=lambda row: (
        row["match_score_mean"],
        row["boundary_abs_mismatch_per_partition"],
        row["cell_abs_mismatch_per_partition"],
    ))
    payload = {
        "definition": "Pre-registered cell-count and boundary-count compatibility; no final graph metric is used.",
        "split": args.split,
        "node_range": [int(args.min_nodes), int(args.max_nodes)],
        "partition_range": [int(args.min_partitions), int(args.max_partitions)],
        "candidate_count": len(candidates),
        "manifest_count": len(paths),
        "eligible_design_count": len(rows),
        "rows": rows,
        "failures": failures,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for row in rows[:25]:
        print(
            row["design_id"],
            f"nodes={row['source_num_nodes']}",
            f"partitions={row['partition_count']}",
            f"score={row['match_score_mean']:.6f}",
            f"boundary_mismatch/partition={row['boundary_abs_mismatch_per_partition']:.3f}",
            f"cell_mismatch/partition={row['cell_abs_mismatch_per_partition']:.3f}",
        )


if __name__ == "__main__":
    main()
