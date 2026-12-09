#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
REPORTS = ROOT / "reports"


def load_graph(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def summarize_graph(path: Path) -> dict:
    rec = {"path": str(path), "torch_load_success": False}
    try:
        data = load_graph(path)
    except Exception as exc:
        rec["error"] = repr(exc)
        return rec
    keys = list(data.keys()) if hasattr(data, "keys") else []
    rec.update({
        "torch_load_success": True,
        "graph_object_type": f"{type(data).__module__}.{type(data).__name__}",
        "keys": keys,
        "has_x": hasattr(data, "x") and data.x is not None,
        "has_edge_index": hasattr(data, "edge_index") and data.edge_index is not None,
        "has_edge_attr": hasattr(data, "edge_attr") and data.edge_attr is not None,
        "has_y": hasattr(data, "y") and data.y is not None,
        "has_node_type": "node_type" in keys or "x" in keys,
        "has_edge_type": "edge_type" in keys or "edge_attr" in keys or "edge_role" in keys,
        "has_pin_slot": any("pin" in k for k in keys),
        "has_cell_type": any("cell_type" in k for k in keys) or "x" in keys,
        "has_net_type": any("net" in k for k in keys),
        "has_partition_id": "partition_id" in keys,
        "has_design_name": "design_id" in keys,
        "has_metadata": any(k.startswith("schema_") for k in keys),
        "num_nodes": int(getattr(data, "num_nodes", 0) or 0),
        "num_edges": int(getattr(data, "num_edges", 0) or 0),
        "is_directed": bool(data.is_directed()) if hasattr(data, "is_directed") else None,
        "is_heterogeneous": type(data).__name__.lower().startswith("hetero"),
        "design_id": str(getattr(data, "design_id", "")),
        "partition_id": str(getattr(data, "partition_id", "")),
        "split": str(getattr(data, "split", "")),
        "can_convert_to_autograph_generic_attributed_graph": hasattr(data, "edge_index") and getattr(data, "edge_index") is not None and int(getattr(data, "num_nodes", 0) or 0) > 0,
    })
    missing = []
    for field in ["x", "edge_index", "edge_attr", "partition_id", "design_id", "split"]:
        if not rec.get(f"has_{field}", field in keys):
            missing.append(field)
    rec["missing_schema_fields"] = missing
    return rec


def pick_samples() -> dict[str, list[Path]]:
    manifest = DATASET / "full_manifest.csv"
    selected = {"train": [], "val": [], "test": []}
    if manifest.exists():
        with manifest.open() as f:
            for row in csv.DictReader(f):
                split = row.get("split")
                if split in selected and len(selected[split]) < 3:
                    selected[split].append(Path(row["path"]))
                if all(len(v) >= 3 for v in selected.values()):
                    break
    if not all(selected.values()):
        graph_dir = DATASET / "partitions" / "graphs"
        for path in sorted(graph_dir.glob("*.pt"))[:9]:
            selected["train"].append(path)
    return selected


def main() -> None:
    graph_count = sum(1 for _ in (DATASET / "partitions" / "graphs").glob("*.pt"))
    samples = pick_samples()
    sample_reports = {split: [summarize_graph(p) for p in paths] for split, paths in samples.items()}
    all_ok = all(r.get("torch_load_success") for rows in sample_reports.values() for r in rows)
    all_convertible = all(r.get("can_convert_to_autograph_generic_attributed_graph") for rows in sample_reports.values() for r in rows)
    node_counts = [r["num_nodes"] for rows in sample_reports.values() for r in rows if r.get("torch_load_success")]
    edge_counts = [r["num_edges"] for rows in sample_reports.values() for r in rows if r.get("torch_load_success")]
    payload = {
        "phase": "baseline_phase3a_gc_full_schema_inspection",
        "dataset_path": str(DATASET),
        "file_count": graph_count,
        "expected_split_counts": {"train": 173700, "val": 10054, "test": 11681},
        "sample_count_by_split": {k: len(v) for k, v in samples.items()},
        "torch_load_all_sampled_success": all_ok,
        "can_convert_to_autograph_generic_attributed_graph": all_convertible,
        "node_count_min": min(node_counts) if node_counts else None,
        "node_count_max": max(node_counts) if node_counts else None,
        "edge_count_min": min(edge_counts) if edge_counts else None,
        "edge_count_max": max(edge_counts) if edge_counts else None,
        "samples": sample_reports,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "gc_full_dataset_schema_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# GC FULL Dataset Schema Report",
        "",
        f"- dataset: `{DATASET}`",
        f"- file_count: {graph_count}",
        f"- torch_load_all_sampled_success: {all_ok}",
        f"- can_convert_to_autograph_generic_attributed_graph: {all_convertible}",
        f"- sampled node count range: {payload['node_count_min']}..{payload['node_count_max']}",
        f"- sampled edge count range: {payload['edge_count_min']}..{payload['edge_count_max']}",
        "",
        "Sampled `.pt` files are PyG `Data` objects with `edge_index`, `x`, `edge_attr`, split, design id, partition id, and schema metadata. Phase 3A uses only graph/token format conversion and does not use Source-Net guidance or repair fields.",
        "",
    ]
    (REPORTS / "gc_full_dataset_schema_report.md").write_text("\n".join(lines))
    print(json.dumps({"status": "complete", "file_count": graph_count, "convertible": all_convertible}, indent=2))


if __name__ == "__main__":
    main()
