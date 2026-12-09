#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path("/path/to/eda_synthesis_baselines")
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scaffold_replace_baseline_repaired_all import (  # noqa: E402
    collect_candidates,
    load_candidate,
    load_label_to_cell,
    load_pin_arities,
)


DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)
DEFAULT_MAPPING = Path(
    "/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/"
    "mapping_v61.txt"
)
DEFAULT_V61 = ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def tv(left: Counter, right: Counter) -> float:
    left_total = sum(left.values()) or 1
    right_total = sum(right.values()) or 1
    return 0.5 * sum(
        abs(left[key] / left_total - right[key] / right_total)
        for key in set(left) | set(right)
    )


def relative(left: int, right: int) -> float:
    return abs(int(left) - int(right)) / max(int(right), 1)


def undirected_neighbors(graph: Any) -> list[set[int]]:
    neighbors = [set() for _ in range(int(graph.num_nodes))]
    for src, dst in graph.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src != dst and 0 <= src < len(neighbors) and 0 <= dst < len(neighbors):
            neighbors[src].add(dst)
            neighbors[dst].add(src)
    return neighbors


def boundary_role(edge_roles: Counter) -> str:
    load = int(edge_roles.get(1, 0))
    driver = int(edge_roles.get(2, 0))
    if load and driver:
        return "inout"
    if load:
        return "load"
    if driver:
        return "driver"
    return "unknown"


def candidate_profile(path: Path, pin_arities: dict[int, tuple[int, int]]) -> dict[str, Any]:
    # Preserve V6.1 edge role/pin metadata. The legacy baseline loader
    # intentionally projects .pt files to x/edge_index only.
    if path.suffix == ".pt":
        raw = torch.load(path, map_location="cpu", weights_only=False)
        graph = raw if hasattr(raw, "x") and hasattr(raw, "edge_index") else load_candidate(path)
    else:
        graph = load_candidate(path)
    labels = [int(value) for value in graph.x.reshape(-1).tolist()]
    neighbors = undirected_neighbors(graph)
    cell_hist = Counter(label for label in labels if label in pin_arities)
    degree_hist = Counter(len(item) for item in neighbors)
    internal_fanout_hist = Counter(
        len(neighbors[idx]) for idx, label in enumerate(labels) if label in {-1, 139}
    )
    boundary_fanout_hist = Counter(
        len(neighbors[idx]) for idx, label in enumerate(labels) if label == 140
    )
    edge_role = getattr(graph, "edge_role", None)
    role_available = bool(edge_role is not None and edge_role.numel() == graph.edge_index.size(1))
    boundary_roles = Counter()
    if role_available:
        roles = edge_role.reshape(-1).tolist()
        incident = [Counter() for _ in labels]
        for edge_id, (src, dst) in enumerate(graph.edge_index.t().tolist()):
            incident[int(src)][int(roles[edge_id])] += 1
            incident[int(dst)][int(roles[edge_id])] += 1
        boundary_roles.update(
            boundary_role(incident[idx]) for idx, label in enumerate(labels) if label == 140
        )
    return {
        "path": str(path),
        "attempt": path.parent.name if path.name == "decoded_graph.pt" else path.stem,
        "node_count": len(labels),
        "edge_count": int(graph.edge_index.size(1)),
        "cell_count": sum(cell_hist.values()),
        "cell_hist": cell_hist,
        "boundary_count": sum(label == 140 for label in labels),
        "degree_hist": degree_hist,
        "internal_fanout_hist": internal_fanout_hist,
        "boundary_fanout_hist": boundary_fanout_hist,
        "boundary_role_hist": boundary_roles,
        "boundary_role_available": role_available,
    }


def target_profile(source: Any, record: dict[str, Any], pin_arities: dict[int, tuple[int, int]]) -> dict[str, Any]:
    gates = set(map(int, record["original_gate_node_ids"]))
    internal_nets = set(map(int, record["internal_net_node_ids"]))
    boundary_records = list(record.get("boundary_records", []))
    boundary_nets = {int(item["original_net_id"]) for item in boundary_records}
    kept = gates | internal_nets | boundary_nets
    local_neighbors = {node: set() for node in kept}
    for src, dst in source.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src in kept and dst in kept and src != dst:
            local_neighbors[src].add(dst)
            local_neighbors[dst].add(src)
    labels = [int(source.x[idx].item()) for idx in gates]
    cell_hist = Counter(label for label in labels if label in pin_arities)
    # A boundary identity is one schema node even when the same full-design net
    # appears at several local gate incidences.
    boundary_degree = Counter()
    for item in boundary_records:
        degree = int(item.get("netlist_local_load_gate_count", 0) or 0)
        degree += int(item.get("netlist_local_driver_gate_count", 0) or 0)
        degree += int(item.get("netlist_local_inout_gate_count", 0) or 0)
        boundary_degree[degree] += 1
    degree_hist = Counter(len(local_neighbors[node]) for node in gates | internal_nets)
    degree_hist.update(boundary_degree)
    return {
        "partition_id": int(record["partition_id"]),
        "node_count": len(gates) + len(internal_nets) + len(boundary_records),
        "edge_count": sum(len(local_neighbors[node]) for node in kept) // 2,
        "cell_count": len(gates),
        "cell_hist": cell_hist,
        "boundary_count": len(boundary_records),
        "degree_hist": degree_hist,
        "internal_fanout_hist": Counter(len(local_neighbors[node]) for node in internal_nets),
        "boundary_fanout_hist": boundary_degree,
        "boundary_role_hist": Counter(str(item.get("netlist_role", "unknown")) for item in boundary_records),
    }


def score(profile: dict[str, Any], target: dict[str, Any]) -> tuple[float, float, dict[str, float]]:
    terms = {
        "cell_count_relative_error": relative(profile["cell_count"], target["cell_count"]),
        "cell_type_TV": tv(profile["cell_hist"], target["cell_hist"]),
        "boundary_count_relative_error": relative(profile["boundary_count"], target["boundary_count"]),
        "node_count_relative_error": relative(profile["node_count"], target["node_count"]),
        "edge_count_relative_error": relative(profile["edge_count"], target["edge_count"]),
        "degree_TV": tv(profile["degree_hist"], target["degree_hist"]),
        "internal_fanout_TV": tv(profile["internal_fanout_hist"], target["internal_fanout_hist"]),
        "boundary_fanout_TV": tv(profile["boundary_fanout_hist"], target["boundary_fanout_hist"]),
    }
    common = (
        terms["cell_count_relative_error"]
        + 0.75 * terms["cell_type_TV"]
        + 0.50 * terms["boundary_count_relative_error"]
        + 0.25 * terms["node_count_relative_error"]
        + 0.10 * terms["edge_count_relative_error"]
        + 0.25 * terms["degree_TV"]
        + 0.25 * terms["internal_fanout_TV"]
        + 0.25 * terms["boundary_fanout_TV"]
    )
    if profile["boundary_role_available"]:
        role_tv = tv(profile["boundary_role_hist"], target["boundary_role_hist"])
    else:
        # Missing semantics are a representation burden. This constant does not
        # alter within-model candidate ranking, so generic baselines are not
        # selected using information absent from their representation.
        role_tv = 1.0
    terms["boundary_role_TV"] = role_tv
    semantic = common + 0.25 * role_tv
    return float(common), float(semantic), terms


def candidate_paths(model: str, v61_root: Path) -> list[Path]:
    if model == "v61":
        return sorted(v61_root.glob("attempt_*/decoded_graph.pt"))
    return collect_candidates(model)


def greedy_unique(rows: list[list[dict[str, Any]]], key: str) -> list[dict[str, Any]]:
    # Targets with the fewest low-score alternatives are assigned first.
    target_order = sorted(range(len(rows)), key=lambda idx: (rows[idx][0][key], len(rows[idx])))
    selected: list[dict[str, Any] | None] = [None] * len(rows)
    used: set[str] = set()
    for target_idx in target_order:
        feasible = [item for item in rows[target_idx] if item["boundary_feasible"]]
        candidates = feasible or rows[target_idx]
        for item in sorted(candidates, key=lambda row: (row[key], row["candidate_index"])):
            if item["path"] not in used:
                selected[target_idx] = item
                used.add(item["path"])
                break
    if any(item is None for item in selected):
        raise RuntimeError("insufficient unique candidates")
    return [item for item in selected if item is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair fixed-budget scaffold candidate matching protocol v2.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING))
    parser.add_argument("--v61-root", default=str(DEFAULT_V61))
    parser.add_argument("--models", default="v61,autograph,g2pt,digress")
    parser.add_argument("--candidate-budget", type=int, default=1024)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    manifest = torch.load(args.manifest, map_location="cpu", weights_only=False)
    source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    pin_arities = load_pin_arities(load_label_to_cell(Path(args.mapping)))
    targets = [target_profile(source, row, pin_arities) for row in manifest["partition_records"]]
    targets.sort(key=lambda row: row["partition_id"])
    output: dict[str, Any] = {
        "version": "fixed_budget_scaffold_matching_v2",
        "candidate_budget": int(args.candidate_budget),
        "target_partition_count": len(targets),
        "selection_features": [
            "cell_count", "cell_type_hist", "boundary_count", "node_count", "edge_count",
            "degree_hist", "internal_fanout_hist", "boundary_fanout_hist",
        ],
        "common_protocol_note": "Only features observable for every method affect common_score.",
        "semantic_protocol_note": "Boundary role contributes only to semantic_score; unavailable role is counted as representation burden.",
        "models": {},
    }
    for model in [item.strip() for item in args.models.split(",") if item.strip()]:
        paths = candidate_paths(model, Path(args.v61_root))[: int(args.candidate_budget)]
        profiles = []
        failures = []
        for candidate_index, path in enumerate(paths):
            try:
                item = candidate_profile(path, pin_arities)
                item["candidate_index"] = candidate_index
                profiles.append(item)
            except Exception as exc:
                failures.append({"candidate_index": candidate_index, "path": str(path), "error": repr(exc)})
        per_target: list[list[dict[str, Any]]] = []
        for target in targets:
            ranked = []
            for profile in profiles:
                common, semantic, terms = score(profile, target)
                ranked.append({
                    "candidate_index": profile["candidate_index"],
                    "path": profile["path"],
                    "attempt": profile["attempt"],
                    "common_score": common,
                    "semantic_score": semantic,
                    "score_terms": terms,
                    "boundary_count": profile["boundary_count"],
                    "boundary_role_available": profile["boundary_role_available"],
                    "boundary_feasible": profile["boundary_count"] >= target["boundary_count"],
                })
            per_target.append(ranked)
        selected = greedy_unique(per_target, "common_score")
        selected_rows = []
        for target, ranked, chosen in zip(targets, per_target, selected):
            feasible_ranked = [row for row in ranked if row["boundary_feasible"]] or ranked
            ordered = sorted(feasible_ranked, key=lambda row: (row["common_score"], row["candidate_index"]))
            semantic_ordered = sorted(feasible_ranked, key=lambda row: (row["semantic_score"], row["candidate_index"]))
            common_rank = next(idx + 1 for idx, row in enumerate(ordered) if row["path"] == chosen["path"])
            semantic_rank = next(idx + 1 for idx, row in enumerate(semantic_ordered) if row["path"] == chosen["path"])
            feasible_indices = sorted(row["candidate_index"] for row in ranked if row["boundary_feasible"])
            success_at = {
                str(k): int(any(idx < k for idx in feasible_indices))
                for k in (1, 16, 64, 1024)
            }
            selected_rows.append({
                "partition_id": target["partition_id"],
                "target_boundary_count": target["boundary_count"],
                **chosen,
                "common_rank": common_rank,
                "semantic_rank": semantic_rank,
                "first_boundary_feasible_candidate_index": feasible_indices[0] if feasible_indices else None,
                "boundary_feasible_candidate_count": len(feasible_indices),
                "boundary_feasible_success_at_k": success_at,
            })
        role_available = sum(int(item["boundary_role_available"]) for item in profiles)
        output["models"][model] = {
            "candidate_paths_seen": len(paths),
            "candidate_profile_success": len(profiles),
            "candidate_profile_failures": failures,
            "boundary_role_available_count": role_available,
            "selected_unique_count": len({row["path"] for row in selected_rows}),
            "selected_count": len(selected_rows),
            "selected_common_score_mean": sum(row["common_score"] for row in selected_rows) / len(selected_rows),
            "selected_common_score_max": max(row["common_score"] for row in selected_rows),
            "selected_common_rank_mean": sum(row["common_rank"] for row in selected_rows) / len(selected_rows),
            "selected_common_rank_max": max(row["common_rank"] for row in selected_rows),
            "success_at_k": {
                str(k): sum(row["boundary_feasible_success_at_k"][str(k)] for row in selected_rows) / len(selected_rows)
                for k in (1, 16, 64, 1024)
            },
            "selected": selected_rows,
        }
    out = Path(args.out_dir)
    write_json(out / "fixed_budget_scaffold_matching_v2.json", output)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
