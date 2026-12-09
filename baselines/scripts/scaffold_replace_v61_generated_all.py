#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

from scaffold_replace_v61_generated_smoke import (
    sorted_generated_boundaries,
    sorted_target_boundaries,
)
from scaffold_endpoint_assignment import (
    assign_boundary_endpoints,
    assign_extra_boundaries_constrained,
    assign_extra_boundaries_many_to_one,
    graph_component_ids,
)
from scaffold_source_pin_metadata import restore_source_edge_metadata


DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def edge_set(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    return {tuple(map(int, item)) for item in edge_index.t().tolist()}


def load_manifest(path: Path) -> dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise TypeError(f"expected dict manifest: {path}")
    return obj


def replacement_path(root: Path, partition_id: int, pattern: str) -> Path:
    return Path(str(root / pattern.format(partition_id=int(partition_id), pid=int(partition_id))))


def replace_all_generated(
    manifest: dict[str, Any],
    *,
    replacement_root: Path,
    replacement_pattern: str,
    partition_ids: list[int],
    net_id: int,
    boundary_stub_id: int,
    selected_paths: dict[int, Path] | None = None,
    extra_boundary_policy: str = "drop",
    missing_boundary_policy: str = "leave",
    source_metadata_mode: str = "contract",
    boundary_matching_policy: str = "endpoint",
    mapping_path: Path = Path(
        "/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt"
    ),
    contract_cache_dir: Path = Path(
        "/path/to/eda_synthesis_baselines/results/source_net_v61/full_design_stitch/scaffold_contract_cache"
    ),
) -> tuple[Data, dict[str, Any]]:
    if boundary_matching_policy not in {"endpoint", "skeleton_group_weighted"}:
        raise ValueError(f"unknown boundary_matching_policy: {boundary_matching_policy}")
    source_graph = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    source_metadata_report: dict[str, Any]
    if source_metadata_mode == "contract":
        source_roles, source_pins, source_pin_names, source_metadata_report = restore_source_edge_metadata(
            source_graph,
            design_id=str(manifest["design_id"]),
            source_graph_path=Path(manifest["source_graph_path"]),
            mapping_path=mapping_path,
            cache_dir=contract_cache_dir,
        )
    else:
        source_roles = torch.zeros(source_graph.edge_index.size(1), dtype=torch.long)
        source_pins = torch.full((source_graph.edge_index.size(1),), -1, dtype=torch.long)
        source_pin_names = []
        source_metadata_report = {"method": "disabled", "graph_match_ok": False}
    source_component_ids = graph_component_ids(source_graph)
    records = {int(row["partition_id"]): row for row in manifest["partition_records"]}
    cut_group_importance: dict[int, float] = {}
    for group in manifest.get("cut_groups", []):
        original_net_id = int(group.get("original_net_id", -1))
        partition_count = len(set(map(int, group.get("partition_ids", []))))
        endpoint_count = len(group.get("stub_refs", []))
        cut_group_importance[original_net_id] = max(
            cut_group_importance.get(original_net_id, 1.0),
            float(max(partition_count, endpoint_count, 1)),
        )

    remove_original: set[int] = set()
    for partition_id in partition_ids:
        record = records[int(partition_id)]
        remove_original.update(map(int, record["original_gate_node_ids"]))
        remove_original.update(map(int, record["internal_net_node_ids"]))

    labels: list[float] = []
    origins: list[str] = []
    old_to_new: dict[int, int] = {}

    def add_node(label: float, origin: str) -> int:
        index = len(labels)
        labels.append(float(label))
        origins.append(origin)
        return index

    for old_idx, label in enumerate(source_graph.x.reshape(-1).tolist()):
        if int(old_idx) in remove_original:
            continue
        old_to_new[int(old_idx)] = add_node(float(label), f"source_keep:{old_idx}")

    edges: list[tuple[int, int]] = []
    attrs: list[int] = []
    edge_roles: list[int] = []
    edge_pin_ids: list[int] = []
    pin_id_to_name: list[str] = list(source_pin_names)
    pin_name_to_id: dict[str, int] = {name: idx for idx, name in enumerate(pin_id_to_name)}
    source_attr = getattr(source_graph, "edge_attr", None)
    if source_attr is not None and source_attr.numel() == source_graph.edge_index.size(1):
        source_attr = source_attr.reshape(-1).to(torch.long)
    else:
        source_attr = None
    for edge_id, (src, dst) in enumerate(source_graph.edge_index.t().tolist()):
        src = int(src)
        dst = int(dst)
        if src in remove_original or dst in remove_original:
            continue
        edges.append((old_to_new[src], old_to_new[dst]))
        attrs.append(int(source_attr[edge_id].item()) if source_attr is not None else 0)
        edge_roles.append(int(source_roles[edge_id].item()))
        edge_pin_ids.append(int(source_pins[edge_id].item()))

    partition_reports = []
    for partition_id in partition_ids:
        record = records[int(partition_id)]
        graph_path = (
            selected_paths[int(partition_id)]
            if selected_paths is not None
            else replacement_path(replacement_root, int(partition_id), replacement_pattern)
        )
        replacement = torch.load(graph_path, map_location="cpu", weights_only=False)
        target_boundaries = sorted_target_boundaries(record)
        target_importance = [
            float(cut_group_importance.get(int(item["original_net_id"]), 1.0))
            for item in target_boundaries
        ]
        generated_boundaries = sorted_generated_boundaries(replacement, boundary_stub_id)
        endpoint_assignment = assign_boundary_endpoints(
            replacement,
            generated_boundaries,
            target_boundaries,
            use_roles=True,
            capacity_aware=(extra_boundary_policy == "merge_constrained"),
            target_importance=(
                target_importance
                if boundary_matching_policy == "skeleton_group_weighted"
                else None
            ),
        )
        assignment_pair_count = len(endpoint_assignment["pairs"])
        boundary_map: dict[int, int] = {}
        for pair in endpoint_assignment["pairs"]:
            generated_idx = int(pair["generated_node"])
            boundary_record = target_boundaries[int(pair["target_index"])]
            original_net_id = int(boundary_record["original_net_id"])
            if original_net_id in old_to_new:
                boundary_map[int(generated_idx)] = old_to_new[original_net_id]
        primary_mapped_count = len(boundary_map)
        extra_assignment = {
            "pairs": [],
            "role_alignment_ops": 0,
            "incidence_alignment_ops": 0,
            "fallback_count": 0,
            "same_cell_collision_violation_count": 0,
            "fanout_violation_count": 0,
            "scaffold_component_violation_count": 0,
        }
        if extra_boundary_policy in {"merge_nearest", "merge_constrained"}:
            unmatched = list(endpoint_assignment["unmatched_generated_nodes"])
            if extra_boundary_policy == "merge_constrained":
                extra_assignment = assign_extra_boundaries_constrained(
                    replacement,
                    unmatched,
                    target_boundaries,
                    primary_pairs=list(endpoint_assignment["pairs"]),
                    use_roles=True,
                    target_component_ids=[
                        int(source_component_ids[int(record["original_net_id"])])
                        for record in target_boundaries
                    ],
                    target_importance=(
                        target_importance
                        if boundary_matching_policy == "skeleton_group_weighted"
                        else None
                    ),
                )
            else:
                extra_assignment = assign_extra_boundaries_many_to_one(
                    replacement,
                    unmatched,
                    target_boundaries,
                    use_roles=True,
                )
            for pair in extra_assignment["pairs"]:
                generated_idx = int(pair["generated_node"])
                boundary_record = target_boundaries[int(pair["target_index"])]
                original_net_id = int(boundary_record["original_net_id"])
                if original_net_id in old_to_new:
                    boundary_map[generated_idx] = old_to_new[original_net_id]
        mapped_count = len(boundary_map)

        local_map: dict[int, int] = {}
        replacement_labels = replacement.x.reshape(-1).to(torch.long)
        for local_idx, raw_label in enumerate(replacement_labels.tolist()):
            label = int(raw_label)
            if label == int(boundary_stub_id):
                if local_idx in boundary_map:
                    local_map[int(local_idx)] = boundary_map[int(local_idx)]
                continue
            if label == int(net_id):
                # Full source graphs use -1 for net/source nodes.
                label = -1
            local_map[int(local_idx)] = add_node(
                float(label),
                f"generated_p{partition_id}:{graph_path.parent.parent.name}:node:{local_idx}",
            )

        replacement_attr = getattr(replacement, "edge_attr", None)
        if replacement_attr is not None and replacement_attr.numel() == replacement.edge_index.size(1):
            replacement_attr = replacement_attr.reshape(-1).to(torch.long)
        else:
            replacement_attr = None
        replacement_role = getattr(replacement, "edge_role", None)
        if replacement_role is not None and replacement_role.numel() == replacement.edge_index.size(1):
            replacement_role = replacement_role.reshape(-1).to(torch.long)
        else:
            replacement_role = None
        replacement_pin = getattr(replacement, "edge_pin_id", None)
        replacement_pin_names = getattr(replacement, "pin_id_to_name", None)
        if not (
            replacement_pin is not None
            and replacement_pin.numel() == replacement.edge_index.size(1)
            and isinstance(replacement_pin_names, list)
        ):
            replacement_pin = None
            replacement_pin_names = []
        else:
            replacement_pin = replacement_pin.reshape(-1).to(torch.long)
        dropped_edges = 0
        for edge_id, (src, dst) in enumerate(replacement.edge_index.t().tolist()):
            src = int(src)
            dst = int(dst)
            if src not in local_map or dst not in local_map:
                dropped_edges += 1
                continue
            edges.append((local_map[src], local_map[dst]))
            attrs.append(int(replacement_attr[edge_id].item()) if replacement_attr is not None else 0)
            edge_roles.append(int(replacement_role[edge_id].item()) if replacement_role is not None else 0)
            global_pin_id = -1
            if replacement_pin is not None:
                local_pin_id = int(replacement_pin[edge_id].item())
                if 0 <= local_pin_id < len(replacement_pin_names):
                    pin_name = str(replacement_pin_names[local_pin_id])
                    if pin_name not in pin_name_to_id:
                        pin_name_to_id[pin_name] = len(pin_id_to_name)
                        pin_id_to_name.append(pin_name)
                    global_pin_id = pin_name_to_id[pin_name]
            edge_pin_ids.append(global_pin_id)

        one_to_many_boundary_splits = 0
        if missing_boundary_policy == "one_to_many_adapter":
            boundary_set = set(map(int, generated_boundaries))
            templates = []
            for edge_id, (src, dst) in enumerate(replacement.edge_index.t().tolist()):
                src, dst = int(src), int(dst)
                boundary_node = src if src in boundary_set else dst if dst in boundary_set else None
                if boundary_node is None:
                    continue
                other = dst if boundary_node == src else src
                if other not in local_map or int(replacement_labels[other].item()) in {net_id, boundary_stub_id}:
                    continue
                role = int(replacement_role[edge_id].item()) if replacement_role is not None else 0
                templates.append((edge_id, boundary_node == src, other, role))
            for missing_ordinal, target_idx in enumerate(endpoint_assignment["unmatched_target_indices"]):
                boundary_record = target_boundaries[int(target_idx)]
                original_net_id = int(boundary_record["original_net_id"])
                if original_net_id not in old_to_new or not templates:
                    continue
                desired_role = (
                    1
                    if int(boundary_record.get("netlist_local_load_gate_count", 0) or 0) > 0
                    else 2
                    if int(boundary_record.get("netlist_local_driver_gate_count", 0) or 0) > 0
                    else 0
                )
                ranked_templates = sorted(
                    templates,
                    key=lambda item: (int(desired_role > 0 and item[3] != desired_role), item[0]),
                )
                edge_id, boundary_is_src, other, role = ranked_templates[
                    missing_ordinal % len(ranked_templates)
                ]
                target_node = old_to_new[original_net_id]
                edges.append(
                    (target_node, local_map[other])
                    if boundary_is_src
                    else (local_map[other], target_node)
                )
                attrs.append(int(replacement_attr[edge_id].item()) if replacement_attr is not None else 0)
                edge_roles.append(role)
                global_pin_id = -1
                if replacement_pin is not None:
                    local_pin_id = int(replacement_pin[edge_id].item())
                    if 0 <= local_pin_id < len(replacement_pin_names):
                        pin_name = str(replacement_pin_names[local_pin_id])
                        if pin_name not in pin_name_to_id:
                            pin_name_to_id[pin_name] = len(pin_id_to_name)
                            pin_id_to_name.append(pin_name)
                        global_pin_id = pin_name_to_id[pin_name]
                edge_pin_ids.append(global_pin_id)
                one_to_many_boundary_splits += 1

        partition_reports.append({
            "partition_id": int(partition_id),
            "replacement_graph_path": str(graph_path),
            "target_boundary_count": len(target_boundaries),
            "generated_boundary_count": len(generated_boundaries),
            "boundary_assignment_pair_count": int(assignment_pair_count),
            "mapped_boundary_count": int(mapped_count),
            "assigned_but_unmapped_boundary_count": int(assignment_pair_count - primary_mapped_count),
            "missing_target_boundary_count": max(0, len(target_boundaries) - assignment_pair_count),
            "extra_generated_boundary_count": max(0, len(generated_boundaries) - len(target_boundaries)),
            "many_to_one_boundary_merge_count": len(extra_assignment["pairs"]),
            "one_to_many_boundary_split_count": int(one_to_many_boundary_splits),
            "extra_boundary_endpoint_assignment": extra_assignment,
            "generated_inserted_node_count": int(len(local_map) - mapped_count),
            "dropped_generated_edge_count": int(dropped_edges),
            "boundary_endpoint_assignment": endpoint_assignment,
            "role_alignment_ops": int(endpoint_assignment["role_alignment_ops"]),
            "incidence_alignment_ops": int(endpoint_assignment["incidence_alignment_ops"]),
            "target_cut_group_importance_mean": (
                sum(target_importance) / max(len(target_importance), 1)
            ),
        })

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    hybrid = Data(
        x=torch.tensor(labels, dtype=source_graph.x.dtype).reshape(-1, 1),
        edge_index=edge_index,
        edge_attr=torch.tensor(attrs, dtype=torch.long),
        edge_role=torch.tensor(edge_roles, dtype=torch.long),
        edge_pin_id=torch.tensor(edge_pin_ids, dtype=torch.long),
        pin_id_to_name=pin_id_to_name,
        scaffold_design_id=manifest["design_id"],
        scaffold_replaced_partition_ids=list(map(int, partition_ids)),
        scaffold_node_origin=origins,
    )

    degree = torch.bincount(hybrid.edge_index.reshape(-1), minlength=hybrid.num_nodes)
    report = {
        "design_id": manifest["design_id"],
        "partition_ids": list(map(int, partition_ids)),
        "source_graph_path": str(manifest["source_graph_path"]),
        "replacement_root": str(replacement_root),
        "replacement_pattern": replacement_pattern,
        "source_num_nodes": int(source_graph.num_nodes),
        "source_edge_count": int(source_graph.edge_index.size(1)),
        "source_unique_edge_count": len(edge_set(source_graph.edge_index)),
        "retained_scaffold_edge_role_metadata_available": bool(source_metadata_report.get("graph_match_ok")),
        "retained_scaffold_edge_pin_metadata_available": bool(source_metadata_report.get("graph_match_ok")),
        "retained_scaffold_metadata_reconstruction": source_metadata_report,
        "hybrid_num_nodes": int(hybrid.num_nodes),
        "hybrid_edge_count": int(hybrid.edge_index.size(1)),
        "hybrid_unique_edge_count": len(edge_set(hybrid.edge_index)),
        "node_count_delta_vs_source": int(hybrid.num_nodes) - int(source_graph.num_nodes),
        "edge_count_delta_vs_source": int(hybrid.edge_index.size(1)) - int(source_graph.edge_index.size(1)),
        "invalid_edge_endpoint": bool(((hybrid.edge_index < 0) | (hybrid.edge_index >= hybrid.num_nodes)).any().item()),
        "isolated_node_count": int((degree == 0).sum().item()),
        "total_target_boundary_count": sum(row["target_boundary_count"] for row in partition_reports),
        "total_generated_boundary_count": sum(row["generated_boundary_count"] for row in partition_reports),
        "total_boundary_assignment_pair_count": sum(row["boundary_assignment_pair_count"] for row in partition_reports),
        "total_mapped_boundary_count": sum(row["mapped_boundary_count"] for row in partition_reports),
        "total_assigned_but_unmapped_boundary_count": sum(row["assigned_but_unmapped_boundary_count"] for row in partition_reports),
        "total_missing_target_boundary_count": sum(row["missing_target_boundary_count"] for row in partition_reports),
        "total_extra_generated_boundary_count": sum(row["extra_generated_boundary_count"] for row in partition_reports),
        "total_dropped_generated_edge_count": sum(row["dropped_generated_edge_count"] for row in partition_reports),
        "total_role_alignment_ops": sum(row["role_alignment_ops"] for row in partition_reports),
        "total_incidence_alignment_ops": sum(row["incidence_alignment_ops"] for row in partition_reports),
        "total_primary_fanout_capacity_violation_count": sum(
            row["boundary_endpoint_assignment"].get("fanout_capacity_violation_count", 0)
            for row in partition_reports
        ),
        "total_primary_fanout_capacity_overflow": sum(
            row["boundary_endpoint_assignment"].get("fanout_capacity_overflow_total", 0)
            for row in partition_reports
        ),
        "boundary_mapping_policy": "minimum_cost_role_and_unique_incidence_assignment",
        "boundary_matching_policy": str(boundary_matching_policy),
        "extra_boundary_policy": str(extra_boundary_policy),
        "total_many_to_one_boundary_merge_count": sum(row["many_to_one_boundary_merge_count"] for row in partition_reports),
        "total_one_to_many_boundary_split_count": sum(row["one_to_many_boundary_split_count"] for row in partition_reports),
        "missing_boundary_policy": str(missing_boundary_policy),
        "total_extra_boundary_fallback_count": sum(row["extra_boundary_endpoint_assignment"].get("fallback_count", 0) for row in partition_reports),
        "total_extra_boundary_same_cell_collision_violation_count": sum(row["extra_boundary_endpoint_assignment"].get("same_cell_collision_violation_count", 0) for row in partition_reports),
        "total_extra_boundary_fanout_violation_count": sum(row["extra_boundary_endpoint_assignment"].get("fanout_violation_count", 0) for row in partition_reports),
        "total_extra_boundary_scaffold_component_violation_count": sum(row["extra_boundary_endpoint_assignment"].get("scaffold_component_violation_count", 0) for row in partition_reports),
        "transported_edge_role_count": int(sum(role in {1, 2} for role in edge_roles)),
        "transported_edge_pin_count": int(sum(pin >= 0 for pin in edge_pin_ids)),
        "global_pin_vocabulary_size": len(pin_id_to_name),
        "source_label_hist_top10": Counter(map(int, source_graph.x.reshape(-1).tolist())).most_common(10),
        "hybrid_label_hist_top10": Counter(map(int, hybrid.x.reshape(-1).tolist())).most_common(10),
        "partitions": partition_reports,
    }
    return hybrid, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Replace multiple scaffold partitions with generated V6.1 graphs.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--replacement-root", required=True)
    parser.add_argument(
        "--replacement-pattern",
        default="p{partition_id}/free_run/attempts/attempt_0000/decoded_graph.pt",
    )
    parser.add_argument("--partition-ids", default="all")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--net-id", type=int, default=139)
    parser.add_argument("--boundary-stub-id", type=int, default=140)
    parser.add_argument("--selection-manifest")
    parser.add_argument("--selection-model", default="v61")
    parser.add_argument(
        "--source-metadata-mode",
        choices=("none", "contract"),
        default="contract",
    )
    parser.add_argument(
        "--mapping",
        default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt",
    )
    parser.add_argument(
        "--contract-cache-dir",
        default="/path/to/eda_synthesis_baselines/results/source_net_v61/full_design_stitch/scaffold_contract_cache",
    )
    parser.add_argument(
        "--extra-boundary-policy",
        choices=("drop", "merge_nearest", "merge_constrained"),
        default="drop",
        help="Diagnostic practical adapter for extra generated boundary nodes.",
    )
    parser.add_argument(
        "--missing-boundary-policy",
        choices=("leave", "one_to_many_adapter"),
        default="leave",
        help="Adapter-layer handling for target boundaries absent from a candidate.",
    )
    parser.add_argument(
        "--boundary-matching-policy",
        choices=("endpoint", "skeleton_group_weighted"),
        default="endpoint",
        help="Optionally prioritize mismatch quality on high-connectivity skeleton cut groups.",
    )
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    if args.partition_ids == "all":
        partition_ids = sorted(int(row["partition_id"]) for row in manifest["partition_records"])
    else:
        partition_ids = [int(value) for value in args.partition_ids.split(",") if value.strip()]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected_paths = None
    if args.selection_manifest:
        selection = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
        selected_paths = {
            int(row["partition_id"]): Path(row["path"])
            for row in selection["models"][args.selection_model]["selected"]
        }
    hybrid, report = replace_all_generated(
        manifest,
        replacement_root=Path(args.replacement_root),
        replacement_pattern=str(args.replacement_pattern),
        partition_ids=partition_ids,
        net_id=int(args.net_id),
        boundary_stub_id=int(args.boundary_stub_id),
        selected_paths=selected_paths,
        extra_boundary_policy=str(args.extra_boundary_policy),
        missing_boundary_policy=str(args.missing_boundary_policy),
        source_metadata_mode=str(args.source_metadata_mode),
        boundary_matching_policy=str(args.boundary_matching_policy),
        mapping_path=Path(args.mapping),
        contract_cache_dir=Path(args.contract_cache_dir),
    )
    graph_path = out / "hybrid_generated_replace_all.pt"
    torch.save(hybrid, graph_path)
    report["hybrid_graph_path"] = str(graph_path)
    write_json(out / "scaffold_generated_replace_all_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
