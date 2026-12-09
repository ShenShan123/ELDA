#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, to_undirected


ROOT = Path("/path/to/eda_synthesis_baselines")
DATA_TOOLS = Path("/path/to/elda_data/tools")
for path in (ROOT / "scripts", DATA_TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from circuit_kahypar.assemble import (  # noqa: E402
    assemble_generated_design,
    compute_partition_interface_profile,
)
from circuit_kahypar.schema import (  # noqa: E402
    classify_partition_graph,
    decode_interface_class_meta,
)
from evaluate_axis_scaffold_assembly_final import incidence_features  # noqa: E402
from run_scaffold_matching_protocol_v2 import load_label_to_cell  # noqa: E402
from scaffold_replace_baseline_repaired_all import load_pin_names  # noqa: E402


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def counter_tv(left: Counter, right: Counter) -> float:
    left_total = float(sum(left.values()) or 1)
    right_total = float(sum(right.values()) or 1)
    return 0.5 * sum(
        abs(float(left.get(key, 0)) / left_total - float(right.get(key, 0)) / right_total)
        for key in set(left) | set(right)
    )


def scalar_distance(left: float, right: float) -> float:
    return abs(float(left) - float(right))


def metric_comparison(graph: Any, reference: Any) -> dict[str, Any]:
    generated = incidence_features(graph)
    target = incidence_features(reference)
    return {
        "generated": {
            key: value
            for key, value in generated.items()
            if not isinstance(value, Counter)
        },
        "reference": {
            key: value
            for key, value in target.items()
            if not isinstance(value, Counter)
        },
        "distance": {
            "cell_count_relative_error": scalar_distance(
                generated["cell_count"] / max(target["cell_count"], 1), 1.0
            ),
            "node_count_relative_error": scalar_distance(
                generated["node_count"] / max(target["node_count"], 1), 1.0
            ),
            "incidence_edge_count_relative_error": scalar_distance(
                generated["incidence_edge_count"] / max(target["incidence_edge_count"], 1), 1.0
            ),
            "density_absolute_error": scalar_distance(generated["density"], target["density"]),
            "average_degree_absolute_error": scalar_distance(
                generated["average_degree"], target["average_degree"]
            ),
            "degree_TV": counter_tv(generated["degree_hist"], target["degree_hist"]),
            "net_incidence_degree_TV": counter_tv(
                generated["net_incidence_degree_hist"], target["net_incidence_degree_hist"]
            ),
            "component_count_absolute_error": abs(
                int(generated["component_count"]) - int(target["component_count"])
            ),
            "relative_component_distance": abs(
                int(generated["component_count"]) - int(target["component_count"])
            ) / max(int(target["component_count"]), 1),
            "lcc_ratio_W1_single_design": scalar_distance(
                generated["lcc_ratio"], target["lcc_ratio"]
            ),
        },
    }


def build_assignments(
    selection: dict[str, Any],
    skeleton: Any,
    meta: dict[str, Any],
    label_to_cell: dict[int, str],
    pin_names: dict[int, tuple[list[str], list[str]]],
) -> list[dict[str, Any]]:
    selected = selection["models"]["v61"]["selected"]
    rows = {int(row["partition_id"]): row for row in selected}
    demand_classes = skeleton.x.reshape(-1).to(torch.long).tolist()
    assignments = []
    for partition_id, demand_class in enumerate(demand_classes):
        row = rows[int(partition_id)]
        graph = torch.load(row["path"], map_location="cpu", weights_only=False)
        # The production V6.1 decoder emits one directed incidence record with
        # aligned role/pin metadata. The generic dataset normalizer expects
        # reciprocal edges, so expand edges and metadata together here.
        edge_feat = torch.stack(
            [
                graph.edge_role.reshape(-1).to(torch.long),
                graph.edge_pin_id.reshape(-1).to(torch.long) + 1,
            ],
            dim=1,
        )
        edge_index, edge_feat = to_undirected(
            graph.edge_index.to(torch.long),
            edge_attr=edge_feat,
            num_nodes=int(graph.num_nodes),
            reduce="max",
        )
        edge_index, edge_feat = coalesce(
            edge_index,
            edge_feat,
            num_nodes=int(graph.num_nodes),
            reduce="max",
        )
        expanded = Data(
            x=graph.x.clone(),
            edge_index=edge_index,
            edge_role=edge_feat[:, 0].reshape(-1),
            edge_pin_id=edge_feat[:, 1].reshape(-1) - 1,
            num_nodes=int(graph.num_nodes),
        )
        if hasattr(graph, "pin_id_to_name"):
            expanded.pin_id_to_name = list(graph.pin_id_to_name)
        graph = expanded
        metrics = classify_partition_graph(graph, meta, label_to_cell=label_to_cell)
        profile = compute_partition_interface_profile(
            graph,
            meta,
            label_to_cell=label_to_cell,
            cell_pin_specs={
                label_to_cell[label]: {"inputs": pins[0], "outputs": pins[1]}
                for label, pins in pin_names.items()
                if label in label_to_cell
            },
        )
        assignments.append(
            {
                "skeleton_node": int(partition_id),
                "demand_class": int(demand_class),
                "supply_class": int(metrics["interface_class"]),
                "exact_match": bool(int(metrics["interface_class"]) == int(demand_class)),
                "pool_index": int(row.get("candidate_index", partition_id)),
                "required_stub_count": int(row.get("target_boundary_count", 0)),
                "demand_buckets": decode_interface_class_meta(int(demand_class), meta),
                "graph": graph,
                "metrics": metrics,
                "interface_profile": profile,
                "assignment_cost": float(row.get("common_score", 0.0)),
                "assignment_cost_terms": dict(row.get("score_terms", {})),
                "assignment_mode": "fixed_budget_target_assignment",
            }
        )
    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate V6.1 partition stitching through the dataset skeleton contract."
    )
    parser.add_argument("--design", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--dataset-root",
        default="/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge",
    )
    parser.add_argument(
        "--mapping",
        default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    meta = torch.load(dataset_root / "meta.pt", map_location="cpu", weights_only=False)
    manifest = torch.load(
        dataset_root / "manifests" / f"{args.design}.pt",
        map_location="cpu",
        weights_only=False,
    )
    skeleton = torch.load(
        dataset_root / "skeletons" / "graphs" / f"{args.design}.pt",
        map_location="cpu",
        weights_only=False,
    )
    reference = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    label_to_cell = load_label_to_cell(Path(args.mapping))
    pin_names = load_pin_names(label_to_cell)
    cell_pin_specs = {
        label_to_cell[label]: {"inputs": pins[0], "outputs": pins[1]}
        for label, pins in pin_names.items()
        if label in label_to_cell
    }
    assignments = build_assignments(
        selection,
        skeleton,
        meta,
        label_to_cell,
        pin_names,
    )

    variants = {
        "single_link": {
            "enable_cut_group_expansion": False,
            "max_cut_groups_per_pair": 1,
        },
        "typed_cut_group_expansion": {
            "enable_cut_group_expansion": True,
            "cut_group_source": "typed_shared_net_group_count",
            "max_cut_groups_per_pair": 64,
            "min_cut_groups_per_pair": 1,
            "cut_group_expansion_mode": "full",
        },
    }
    out_dir = Path(args.out_dir)
    summary: dict[str, Any] = {
        "design": args.design,
        "source_graph_path": str(manifest["source_graph_path"]),
        "selection": str(Path(args.selection)),
        "view": "deduplicated undirected cell-net incidence",
        "skeleton_node_count": int(skeleton.num_nodes),
        "variants": {},
    }
    for name, kwargs in variants.items():
        (out_dir / name).mkdir(parents=True, exist_ok=True)
        assembled, report = assemble_generated_design(
            skeleton,
            assignments,
            meta,
            mode="conservative",
            label_to_cell=label_to_cell,
            semantic_projection=False,
            cell_pin_specs=cell_pin_specs,
            interface_aware_stub_ordering=True,
            **kwargs,
        )
        comparison = metric_comparison(assembled, reference)
        torch.save(assembled, out_dir / name / "assembled.pt")
        write_json(out_dir / name / "assembly_report.json", report)
        write_json(out_dir / name / "metric_comparison.json", comparison)
        summary["variants"][name] = {
            "assembly": {
                "requested_skeleton_edges": report["requested_skeleton_edges"],
                "realized_skeleton_edges": report["realized_skeleton_edges"],
                "dropped_skeleton_edges": report["dropped_skeleton_edges"],
                "requested_cut_group_count": report["requested_cut_group_count"],
                "realized_cut_group_count": report["realized_cut_group_count"],
                "dropped_cut_group_count": report["dropped_cut_group_count"],
                "cut_group_realization_ratio": report["cut_group_realization_ratio"],
                "role_loss_rate": report["role_loss_rate"],
            },
            **comparison,
        }
    write_json(out_dir / "skeleton_guided_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
