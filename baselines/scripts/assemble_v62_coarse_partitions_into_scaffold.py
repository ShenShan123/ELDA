#!/usr/bin/env python3
"""Assemble V6.2 coarse-profile partitions using only public boundary contracts."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def interval_distance(value: int, interval: list[float]) -> float:
    """Match the frozen-range distance used by the unified baselines."""
    low, high = float(interval[0]), float(interval[1])
    if low <= value <= high:
        return 0.0
    return min(abs(value - low), abs(value - high)) / max(high - low + 1.0, 1.0)


def select_candidate(
    root: Path,
    pid: int,
    public_row: dict[str, Any],
    selection_policy: str,
    boundary_id: int,
) -> tuple[Path, dict[str, Any]]:
    """Select without consulting held-out partition internals or graph metrics."""
    imports = sum(
        row["direction"] in {"IMPORT", "BIDIRECTIONAL"}
        for row in public_row["boundary_contract"]
    )
    candidates = []
    attempts_root = root / f"p{pid}/candidates/attempts"
    for report_path in sorted(attempts_root.glob("attempt_*/report.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        attempt_index = int(report.get("attempt", int(report_path.parent.name.split("_")[-1])))
        if attempt_index >= 64 or not report.get("strict_pass") or not report.get("yosys_valid"):
            continue
        graph_path = report_path.parent / "decoded_graph.pt"
        if not graph_path.exists():
            continue
        if selection_policy == "first_strict_yosys":
            return graph_path, {
                "policy": selection_policy,
                "attempt_index": attempt_index,
                "eligible_candidate_count_seen": 1,
                "condition_score": None,
                "condition_score_components": None,
            }
        graph = torch.load(graph_path, map_location="cpu", weights_only=False)
        labels = [int(v) for v in graph.x.reshape(-1).tolist()]
        boundary_count = sum(label == boundary_id for label in labels)
        cond = public_row["size_condition"]
        components = {
            "cell_range_distance": interval_distance(
                int(report["cell_count"]), cond["cell_count"]["train_frozen_range"]
            ),
            "demand_range_distance": interval_distance(
                int(report["demand_count"]), cond["demand_count"]["train_frozen_range"]
            ),
            "source_range_distance": interval_distance(
                int(report["source_count"]), cond["source_count"]["train_frozen_range"]
            ),
            "visible_import_count_relative_error": abs(boundary_count - imports) / max(imports, 1),
        }
        score = sum(components.values())
        candidates.append((score, attempt_index, graph_path, components, boundary_count))
    if not candidates:
        raise FileNotFoundError(f"p{pid}: no strict+Yosys candidate inside fixed attempts [0, 63]")
    score, attempt_index, graph_path, components, boundary_count = min(
        candidates, key=lambda item: (item[0], item[1])
    )
    return graph_path, {
        "policy": selection_policy,
        "attempt_index": attempt_index,
        "eligible_candidate_count_seen": len(candidates),
        "condition_score": score,
        "condition_score_components": components,
        "candidate_boundary_count_for_selection": boundary_count,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--candidate-root", required=True)
    ap.add_argument("--candidate-pattern", default="AUTO_STRICT_YOSYS")
    ap.add_argument(
        "--selection-policy",
        choices=("first_strict_yosys", "condition_only_fixed64"),
        default="first_strict_yosys",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--net-id", type=int, default=139)
    ap.add_argument("--boundary-id", type=int, default=140)
    args = ap.parse_args()

    manifest = torch.load(args.manifest, map_location="cpu", weights_only=False)
    schedule = json.loads(Path(args.schedule).read_text(encoding="utf-8"))
    if not schedule["heldout_audit"]["strict_design_family_heldout"]:
        raise ValueError("assembly requires strict design-family-heldout schedule")
    public = {int(row["partition_id"]): row for row in schedule["partitions"]}
    records = {int(row["partition_id"]): row for row in manifest["partition_records"]}
    if set(public) != set(records):
        raise ValueError("schedule/manifest partition mismatch")
    source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)

    remove: set[int] = set()
    for record in records.values():
        remove.update(map(int, record["original_gate_node_ids"]))
        remove.update(map(int, record["internal_net_node_ids"]))

    labels: list[float] = []
    origins: list[str] = []
    old_to_new: dict[int, int] = {}
    def add_node(label: float, origin: str) -> int:
        idx = len(labels); labels.append(float(label)); origins.append(origin); return idx
    for old, label in enumerate(source.x.reshape(-1).tolist()):
        if old not in remove:
            old_to_new[old] = add_node(float(label), f"scaffold:{old}")

    edges: list[tuple[int, int]] = []
    roles: list[int] = []
    pins: list[int] = []
    pin_names: list[str] = []
    pin_to_id: dict[str, int] = {}
    # Retained scaffold edges have no reliable direction metadata in GC_FULL.
    for src, dst in source.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src in old_to_new and dst in old_to_new:
            edges.append((old_to_new[src], old_to_new[dst])); roles.append(0); pins.append(-1)

    totals = Counter()
    partition_reports = []
    root = Path(args.candidate_root)
    for pid in sorted(records):
        contract = list(public[pid]["boundary_contract"])
        imports = [row for row in contract if row["direction"] in {"IMPORT", "BIDIRECTIONAL"}]
        exports = [row for row in contract if row["direction"] in {"EXPORT", "BIDIRECTIONAL"}]
        if args.candidate_pattern == "AUTO_STRICT_YOSYS":
            candidate_path, selection_audit = select_candidate(
                root, pid, public[pid], args.selection_policy, args.boundary_id
            )
        else:
            candidate_path = root / args.candidate_pattern.format(pid=pid, partition_id=pid)
            selection_audit = {
                "policy": "explicit_candidate_pattern",
                "attempt_index": None,
                "eligible_candidate_count_seen": None,
                "condition_score": None,
                "condition_score_components": None,
            }
        if not candidate_path.exists():
            raise FileNotFoundError(candidate_path)
        graph = torch.load(candidate_path, map_location="cpu", weights_only=False)
        x = [int(v) for v in graph.x.reshape(-1).tolist()]
        boundary_nodes = [idx for idx, label in enumerate(x) if label == args.boundary_id]
        edge_role = getattr(graph, "edge_role", graph.edge_attr).reshape(-1).to(torch.long)
        edge_pin = getattr(graph, "edge_pin_id", None)
        local_pin_names = list(getattr(graph, "pin_id_to_name", []))
        edge_pin = edge_pin.reshape(-1).to(torch.long) if torch.is_tensor(edge_pin) else None

        # This audit is deliberately performed only after the fixed-order legal
        # candidate has been selected.  It cannot affect generation or ranking.
        target_gate_ids = [int(v) for v in records[pid]["original_gate_node_ids"]]
        target_inventory = sorted(int(source.x[v].item()) for v in target_gate_ids)
        candidate_inventory = sorted(v for v in x if v not in {args.net_id, args.boundary_id})
        target_scope = set(target_gate_ids)
        target_scope.update(int(v) for v in records[pid]["internal_net_node_ids"])
        target_scope.update(int(v["scaffold_net_id"]) for v in contract)
        source_neighbors = {v: set() for v in target_scope}
        for src, dst in source.edge_index.t().tolist():
            src, dst = int(src), int(dst)
            if src in target_scope and dst in target_scope and src != dst:
                source_neighbors[src].add(dst); source_neighbors[dst].add(src)
        candidate_neighbors = [set() for _ in x]
        for src, dst in graph.edge_index.t().tolist():
            src, dst = int(src), int(dst)
            if src != dst:
                candidate_neighbors[src].add(dst); candidate_neighbors[dst].add(src)
        target_cell_degree_signature = sorted(
            (int(source.x[v].item()), len(source_neighbors[v])) for v in target_gate_ids
        )
        candidate_cell_degree_signature = sorted(
            (label, len(candidate_neighbors[v]))
            for v, label in enumerate(x) if label not in {args.net_id, args.boundary_id}
        )

        # Candidate output-source net nodes are recognized by a role-2 cell edge.
        output_nets = []
        for eid, (src, dst) in enumerate(graph.edge_index.t().tolist()):
            if int(edge_role[eid]) != 2:
                continue
            if x[int(src)] not in {args.net_id, args.boundary_id} and x[int(dst)] == args.net_id:
                output_nets.append(int(dst))
            elif x[int(dst)] not in {args.net_id, args.boundary_id} and x[int(src)] == args.net_id:
                output_nets.append(int(src))
        output_nets = list(dict.fromkeys(output_nets))
        if len(output_nets) < len(exports):
            raise RuntimeError(f"p{pid}: insufficient output sources for export contract")

        local: dict[int, int] = {}
        # Every generated boundary source is adapted to a real import identity.
        # Extra sources are consolidated round-robin instead of dropping loads.
        import_targets = imports or contract
        if boundary_nodes and not import_targets:
            raise RuntimeError(f"p{pid}: candidate has boundary sources but scaffold has no boundary nets")
        for ordinal, node in enumerate(boundary_nodes):
            target = import_targets[ordinal % len(import_targets)]
            local[node] = old_to_new[int(target["scaffold_net_id"])]
        totals["boundary_identity_role_adapter_ops"] += len(boundary_nodes)
        totals["extra_boundary_consolidations"] += max(0, len(boundary_nodes) - len(imports))
        totals["missing_import_identities"] += max(0, len(imports) - len(boundary_nodes))

        # Export adaptation maps a generated output-source net onto the real
        # scaffold net.  Which output is chosen depends only on canonical
        # candidate order, never on the removed target partition.
        used_output_nodes = set()
        for target, node in zip(exports, output_nets):
            local[node] = old_to_new[int(target["scaffold_net_id"])]
            used_output_nodes.add(node)
        totals["export_identity_role_adapter_ops"] += len(exports)

        for node, label in enumerate(x):
            if node in local:
                continue
            local[node] = add_node(
                -1.0 if label == args.net_id else float(label),
                f"v62_p{pid}:{candidate_path.name}:node:{node}",
            )

        for eid, (src, dst) in enumerate(graph.edge_index.t().tolist()):
            edges.append((local[int(src)], local[int(dst)]))
            roles.append(int(edge_role[eid]))
            global_pin = -1
            if edge_pin is not None:
                local_pin = int(edge_pin[eid])
                if 0 <= local_pin < len(local_pin_names):
                    name = str(local_pin_names[local_pin])
                    if name not in pin_to_id:
                        pin_to_id[name] = len(pin_names); pin_names.append(name)
                    global_pin = pin_to_id[name]
            pins.append(global_pin)

        partition_reports.append({
            "partition_id": pid,
            "candidate_path": str(candidate_path),
            "selection_audit": selection_audit,
            "candidate_cell_count": sum(label not in {args.net_id, args.boundary_id} for label in x),
            "candidate_boundary_source_count": len(boundary_nodes),
            "candidate_output_source_count": len(output_nets),
            "contract_import_count": len(imports),
            "contract_export_count": len(exports),
            "extra_boundary_consolidations": max(0, len(boundary_nodes) - len(imports)),
            "missing_import_identities": max(0, len(imports) - len(boundary_nodes)),
            "export_adapter_ops": len(exports),
            "post_selection_novelty_audit": {
                "candidate_inventory_equals_heldout_target": candidate_inventory == target_inventory,
                "candidate_cell_count_abs_diff": abs(len(candidate_inventory) - len(target_inventory)),
                "candidate_inventory_and_cell_degree_signature_equals_heldout_target": (
                    candidate_inventory == target_inventory
                    and candidate_cell_degree_signature == target_cell_degree_signature
                ),
            },
        })

    # Canonical de-duplication preserves the first role/pin annotation.
    seen = set(); dedup_edges=[]; dedup_roles=[]; dedup_pins=[]
    for edge, role, pin in zip(edges, roles, pins):
        if edge in seen or edge[0] == edge[1]:
            totals["deduplicated_or_self_incidence"] += 1
            continue
        seen.add(edge); dedup_edges.append(edge); dedup_roles.append(role); dedup_pins.append(pin)
    edge_index = torch.tensor(dedup_edges, dtype=torch.long).t().contiguous()
    hybrid = Data(
        x=torch.tensor(labels, dtype=source.x.dtype).reshape(-1, 1),
        edge_index=edge_index,
        edge_attr=torch.tensor(dedup_roles, dtype=torch.long),
        edge_role=torch.tensor(dedup_roles, dtype=torch.long),
        edge_pin_id=torch.tensor(dedup_pins, dtype=torch.long),
        pin_id_to_name=pin_names,
        scaffold_design_id=manifest["design_id"],
        scaffold_node_origin=origins,
        condition_policy=schedule["condition_policy"],
    )
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    graph_path = out / "assembled_v62_coarse_scaffold.pt"; torch.save(hybrid, graph_path)
    native_boundary_count_mismatch = sum(
        abs(row["candidate_boundary_source_count"] - row["contract_import_count"])
        + max(0, row["contract_export_count"] - row["candidate_output_source_count"])
        for row in partition_reports
    )
    # Consolidation is a diagnostic subset of boundary identity assignment,
    # not a second repair.  Keep the atomic repair sum free of double counting.
    repair_ops_total = (
        totals["boundary_identity_role_adapter_ops"]
        + totals["export_identity_role_adapter_ops"]
        + totals["missing_import_identities"]
        + totals["deduplicated_or_self_incidence"]
    )
    report = {
        "version": "v62_coarse_scaffold_adapter_v1",
        "design_id": manifest["design_id"],
        "strict_design_family_heldout": True,
        "condition_policy": schedule["condition_policy"],
        "target_internal_information_accessed_by_generation_or_selection": False,
        "candidate_selection": (
            "best baseline-matched allowed-condition score inside fixed attempts [0,63]; "
            "tie broken by attempt index"
            if args.selection_policy == "condition_only_fixed64"
            else "first strict+Yosys candidate in fixed attempt order"
        ),
        "boundary_assignment_policy": "canonical round-robin over visible import identities",
        "novelty_audit_timing": "post-selection only; never used by generation or ranking",
        "graph_path": str(graph_path),
        "node_count": int(hybrid.num_nodes),
        "edge_count": int(hybrid.edge_index.size(1)),
        "native_boundary_count_mismatch": int(native_boundary_count_mismatch),
        "repair_totals": dict(totals),
        "repair_ops_total": int(repair_ops_total),
        "repair_ops_definition": (
            "boundary identity/role assignments + export identity/role assignments + "
            "unfilled import identities + deduplicated/self incidence; extra consolidations "
            "are a reported subset and are not double-counted"
        ),
        "partitions": partition_reports,
        "novel_partition_count": sum(
            not row["post_selection_novelty_audit"][
                "candidate_inventory_and_cell_degree_signature_equals_heldout_target"
            ]
            for row in partition_reports
        ),
    }
    write_json(out / "assembly_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
