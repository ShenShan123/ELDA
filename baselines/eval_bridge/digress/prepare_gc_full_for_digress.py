#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import Data


ROOT = Path("/path/to/eda_synthesis_baselines")
DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
OUT = ROOT / "results/digress"
PREP = OUT / "prepared_inputs"
REPORTS = OUT / "reports"

TIERS = {
    "tiny": {"train": 512, "val": 128, "test": 128, "materialize": True},
    "pilot": {"train": 5000, "val": 512, "test": 512, "materialize": True},
    "full_optional": {"train": 173700, "val": 10054, "test": 11681, "materialize": False},
}


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(math.ceil(q * len(values))) - 1))
    return values[idx]


def stats(values):
    values = list(values)
    if not values:
        return {"mean": None, "median": None, "p95": None, "p99": None, "max": None}
    return {
        "mean": float(statistics.mean(values)),
        "median": float(statistics.median(values)),
        "p95": float(quantile(values, 0.95)),
        "p99": float(quantile(values, 0.99)),
        "max": float(max(values)),
    }


def read_manifest():
    rows = []
    with (DATASET / "full_manifest.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def estimate_node_count(row):
    fields = ["gate_count", "edge_or_excess_count", "synthetic_endpoint_count", "private_output_count"]
    total = 0
    for field in fields:
        try:
            total += int(float(row.get(field, 0) or 0))
        except ValueError:
            pass
    return total


def load_graph(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)


def one_hot_data(src, original_graph_id: str, node_classes: int, edge_classes: int):
    x_int = src.x.long().view(-1)
    e_int = src.edge_attr.long().view(-1) if getattr(src, "edge_attr", None) is not None else torch.zeros(src.edge_index.shape[1], dtype=torch.long)
    x = F.one_hot(x_int.clamp(min=0, max=node_classes - 1), num_classes=node_classes).float()
    # Reserve edge class 0 for DiGress no-edge; real edge categories are shifted by 1.
    edge_attr = F.one_hot((e_int + 1).clamp(min=1, max=edge_classes - 1), num_classes=edge_classes).float()
    y = torch.zeros([1, 0]).float()
    return Data(
        x=x,
        edge_index=src.edge_index.long(),
        edge_attr=edge_attr,
        y=y,
        n_nodes=torch.tensor([int(src.num_nodes)], dtype=torch.long),
        original_graph_id=original_graph_id,
        source_path=str(getattr(src, "source_path", "")),
    )


def graph_summary(path: str):
    g = load_graph(path)
    n = int(g.num_nodes)
    e = int(g.edge_index.shape[1])
    density = float(e / max(1, n * (n - 1)))
    return {
        "node_count": n,
        "edge_count": e,
        "density": density,
        "node_type_max": int(g.x.max().item()) if hasattr(g, "x") and g.x.numel() else 0,
        "edge_type_max": int(g.edge_attr.max().item()) if hasattr(g, "edge_attr") and g.edge_attr.numel() else 0,
    }


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows = read_manifest()
    by_split = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)

    split_counts = {split: len(items) for split, items in sorted(by_split.items())}
    est_nodes = [estimate_node_count(r) for r in rows]
    manifest_edges = [int(float(r.get("edge_or_excess_count", 0) or 0)) for r in rows]
    manifest_density = [e / max(1, n * (n - 1)) for n, e in zip(est_nodes, manifest_edges)]

    # Exact graph stats on the materialized pilot-sized prefix, enough for feasibility and adapter validation.
    pilot_paths = []
    for split, count in TIERS["pilot"].items():
        if split == "materialize":
            continue
        pilot_paths.extend([r["path"] for r in by_split[split][:count]])

    exact = []
    failures = []
    for path in pilot_paths:
        try:
            exact.append(graph_summary(path))
        except Exception as exc:
            failures.append({"path": path, "error": repr(exc)})

    max_node_type = max([g["node_type_max"] for g in exact] or [0])
    max_edge_type = max([g["edge_type_max"] for g in exact] or [0])
    node_classes = max_node_type + 1
    edge_classes = max_edge_type + 2

    converted = 0
    conversion_failures = []
    tier_reports = {}

    for tier, cfg in TIERS.items():
        tier_dir = PREP / tier
        raw_dir = tier_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        tier_meta = {"tier": tier, "materialized_raw_pt": bool(cfg["materialize"]), "splits": {}}
        for split in ["train", "val", "test"]:
            selected = by_split[split][: cfg[split]]
            split_manifest = raw_dir / f"{split}_paths.jsonl"
            with split_manifest.open("w") as f:
                for row in selected:
                    f.write(json.dumps({"original_graph_id": Path(row["path"]).stem, "path": row["path"], "split": split}) + "\n")

            if cfg["materialize"]:
                data_list = []
                for row in selected:
                    try:
                        src = load_graph(row["path"])
                        data_list.append(one_hot_data(src, Path(row["path"]).stem, node_classes, edge_classes))
                        converted += 1
                    except Exception as exc:
                        conversion_failures.append({"path": row["path"], "split": split, "error": repr(exc)})
                torch.save(data_list, raw_dir / f"{split}.pt")
            tier_meta["splits"][split] = {"requested": cfg[split], "available": len(selected), "path_manifest": str(split_manifest)}
        write_json(tier_dir / "dataset_meta.json", {
            **tier_meta,
            "dataset_name": f"gc_full_{tier}",
            "node_classes": node_classes,
            "edge_classes": edge_classes,
            "typed_version_available": True,
            "untyped_version_available": False,
            "source_net_guidance_used": False,
            "repair_used": False,
            "verilog_used": False,
        })
        tier_reports[tier] = tier_meta

    exact_nodes = [g["node_count"] for g in exact]
    exact_edges = [g["edge_count"] for g in exact]
    exact_density = [g["density"] for g in exact]
    size_report = {
        "dataset": str(DATASET),
        "split_counts": split_counts,
        "manifest_estimated_node_count": stats(est_nodes),
        "manifest_edge_or_excess_count": stats(manifest_edges),
        "manifest_density_estimate": stats(manifest_density),
        "pilot_prefix_exact_sample_count": len(exact),
        "pilot_prefix_node_count": stats(exact_nodes),
        "pilot_prefix_edge_count": stats(exact_edges),
        "pilot_prefix_density": stats(exact_density),
        "connected_component_count_mean": None,
        "node_type_vocabulary_size": node_classes,
        "edge_type_vocabulary_size_including_no_edge": edge_classes,
        "memory_risk": "high",
        "memory_risk_reason": "Official DiGress uses dense adjacency tensors and README recommends SparseDiff for graphs above 100-200 nodes; GC_FULL pilot prefix p95 node count is above that range.",
        "source_net_guidance_used": False,
        "repair_used": False,
        "verilog_used": False,
    }
    write_json(REPORTS / "gc_full_graph_size_report.json", size_report)

    adapter_report = {
        "tiny_train_count": TIERS["tiny"]["train"],
        "tiny_val_count": TIERS["tiny"]["val"],
        "tiny_test_count": TIERS["tiny"]["test"],
        "pilot_train_count": TIERS["pilot"]["train"],
        "pilot_val_count": TIERS["pilot"]["val"],
        "pilot_test_count": TIERS["pilot"]["test"],
        "full_train_count": split_counts.get("train", 0),
        "full_val_count": split_counts.get("val", 0),
        "full_test_count": split_counts.get("test", 0),
        "conversion_success_count": converted,
        "conversion_failure_count": len(conversion_failures),
        "conversion_failures_path": str(REPORTS / "digress_input_adapter_failures.json"),
        "max_nodes": size_report["pilot_prefix_node_count"]["max"],
        "p95_nodes": size_report["pilot_prefix_node_count"]["p95"],
        "p99_nodes": size_report["pilot_prefix_node_count"]["p99"],
        "max_edges": size_report["pilot_prefix_edge_count"]["max"],
        "p95_edges": size_report["pilot_prefix_edge_count"]["p95"],
        "p99_edges": size_report["pilot_prefix_edge_count"]["p99"],
        "node_type_vocab_size_if_available": node_classes,
        "edge_type_vocab_size_if_available": edge_classes,
        "typed_version_available": True,
        "untyped_version_available": False,
        "full_optional_materialized": False,
        "full_optional_status": "path_manifest_only_until_tiny_pilot_success",
        "source_net_guidance_used": False,
        "repair_used": False,
        "verilog_used": False,
        "tiers": tier_reports,
    }
    write_json(REPORTS / "digress_input_adapter_report.json", adapter_report)
    write_json(REPORTS / "digress_input_adapter_failures.json", conversion_failures)

    (REPORTS / "gc_full_graph_size_report.md").write_text(
        "# GC_FULL Graph Size Report\n\n"
        f"- train / val / test: {split_counts.get('train', 0)} / {split_counts.get('val', 0)} / {split_counts.get('test', 0)}\n"
        f"- pilot-prefix exact p95 nodes: {size_report['pilot_prefix_node_count']['p95']}\n"
        f"- pilot-prefix exact max nodes: {size_report['pilot_prefix_node_count']['max']}\n"
        f"- pilot-prefix exact p95 edges: {size_report['pilot_prefix_edge_count']['p95']}\n"
        f"- node type vocab size: {node_classes}\n"
        f"- edge type vocab size including no-edge: {edge_classes}\n"
        f"- memory risk: high\n\n"
        "DiGress uses dense adjacency tensors. The official README recommends SparseDiff for graphs above 100-200 nodes, so GC_FULL is scale-risky. Tiny/pilot inputs are prepared for controlled smoke testing only.\n"
    )
    (REPORTS / "digress_input_adapter_report.md").write_text(
        "# DiGress Input Adapter Report\n\n"
        "The adapter converted GC_FULL PyG integer node/edge categories into DiGress-compatible one-hot PyG graphs. Edge class 0 is reserved for no-edge; observed edge categories are shifted by 1.\n\n"
        f"- tiny: {TIERS['tiny']['train']} / {TIERS['tiny']['val']} / {TIERS['tiny']['test']}\n"
        f"- pilot: {TIERS['pilot']['train']} / {TIERS['pilot']['val']} / {TIERS['pilot']['test']}\n"
        f"- full_optional: path manifests only, {split_counts.get('train', 0)} / {split_counts.get('val', 0)} / {split_counts.get('test', 0)}\n"
        f"- conversion success count: {converted}\n"
        f"- conversion failure count: {len(conversion_failures)}\n"
        "- source_net_guidance_used: false\n"
        "- repair_used: false\n"
        "- verilog_used: false\n"
    )

    print(json.dumps(adapter_report, indent=2))


if __name__ == "__main__":
    main()
