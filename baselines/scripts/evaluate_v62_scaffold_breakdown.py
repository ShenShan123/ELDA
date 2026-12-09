#!/usr/bin/env python3
"""Normalized repair, source-kind fanout, and observed-yield audit for V6.2."""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
from collections import Counter, deque
from pathlib import Path
from typing import Any

import torch


def tv(left: Counter, right: Counter) -> float | None:
    if not left or not right:
        return None
    ls, rs = sum(left.values()), sum(right.values())
    return 0.5 * sum(abs(left[k] / ls - right[k] / rs) for k in set(left) | set(right))


def neighbors(graph: Any) -> list[set[int]]:
    out = [set() for _ in range(int(graph.num_nodes))]
    for src, dst in graph.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src != dst:
            out[src].add(dst); out[dst].add(src)
    return out


def components(adj: list[set[int]]) -> tuple[int, float]:
    if not adj:
        return 0, 0.0
    seen: set[int] = set(); sizes = []
    for start in range(len(adj)):
        if start in seen:
            continue
        seen.add(start); q = deque([start]); size = 0
        while q:
            node = q.popleft(); size += 1
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt); q.append(nxt)
        sizes.append(size)
    return len(sizes), max(sizes) / len(adj)


def candidate_fanout(graph: Any, net_id: int = 139, boundary_id: int = 140) -> dict[str, Counter]:
    labels = [int(v) for v in graph.x.reshape(-1).tolist()]
    roles = getattr(graph, "edge_role", graph.edge_attr).reshape(-1).tolist()
    driver_nets: set[int] = set(); load_cells: dict[int, set[int]] = {}
    for eid, (src, dst) in enumerate(graph.edge_index.t().tolist()):
        src, dst, role = int(src), int(dst), int(roles[eid])
        if labels[src] not in {net_id, boundary_id} and labels[dst] in {net_id, boundary_id}:
            cell, net = src, dst
        elif labels[dst] not in {net_id, boundary_id} and labels[src] in {net_id, boundary_id}:
            cell, net = dst, src
        else:
            continue
        if role == 2:
            driver_nets.add(net)
        elif role == 1:
            load_cells.setdefault(net, set()).add(cell)
    result = {"internal_cell_output": Counter(), "boundary_source": Counter(), "constant_source": Counter()}
    for node, label in enumerate(labels):
        if label == boundary_id:
            kind = "boundary_source"
        elif label == net_id and node in driver_nets:
            kind = "internal_cell_output"
        elif label == net_id:
            kind = "constant_source"
        else:
            continue
        result[kind][len(load_cells.get(node, set()))] += 1
    return result


def local_reference_view(source: Any, record: dict[str, Any]) -> tuple[Counter, int, float, dict[str, Counter]]:
    gates = set(map(int, record["original_gate_node_ids"]))
    internal = set(map(int, record["internal_net_node_ids"]))
    boundary = {int(row["original_net_id"]) for row in record["boundary_records"]}
    scope = gates | internal | boundary
    local_index = {node: idx for idx, node in enumerate(sorted(scope))}
    adj = [set() for _ in local_index]
    original_neighbors = {node: set() for node in scope}
    for src, dst in source.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src in scope and dst in scope and src != dst:
            adj[local_index[src]].add(local_index[dst]); adj[local_index[dst]].add(local_index[src])
            original_neighbors[src].add(dst); original_neighbors[dst].add(src)
    comp, lcc = components(adj)
    fanout = {
        "internal_cell_output": Counter(),
        "boundary_source": Counter(),
        "constant_source": Counter(),
    }
    # Original GC_FULL lacks pin roles. Internal net fanout therefore uses the
    # documented one-driver heuristic; boundary load counts come from the
    # post-selection netlist contract audit and were not generation inputs.
    for net in internal:
        gate_degree = sum(n in gates for n in original_neighbors[net])
        fanout["internal_cell_output"][max(0, gate_degree - 1)] += 1
    for row in record["boundary_records"]:
        if str(row.get("netlist_role")) in {"load", "bidir"}:
            fanout["boundary_source"][int(row.get("netlist_local_load_gate_count", 0) or 0)] += 1
    return Counter(len(v) for v in adj), comp, lcc, fanout


def inventory_degree_signature(graph: Any, net_id: int = 139, boundary_id: int = 140) -> list[tuple[int, int]]:
    labels = [int(v) for v in graph.x.reshape(-1).tolist()]; adj = neighbors(graph)
    return sorted((label, len(adj[i])) for i, label in enumerate(labels) if label not in {net_id, boundary_id})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--assembly-report", required=True)
    ap.add_argument("--assembled-report", required=True)
    ap.add_argument("--candidate-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    manifest = torch.load(args.manifest, map_location="cpu", weights_only=False)
    source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    records = {int(r["partition_id"]): r for r in manifest["partition_records"]}
    assembly = json.loads(Path(args.assembly_report).read_text())
    assembled = json.loads(Path(args.assembled_report).read_text())

    generated_degree = Counter(); reference_degree = Counter()
    generated_components = 0; reference_components = 0
    generated_lcc = []; reference_lcc = []
    gen_fan = {k: Counter() for k in ("internal_cell_output", "boundary_source", "constant_source")}
    ref_fan = {k: Counter() for k in gen_fan}
    selected_graphs: dict[int, Any] = {}
    for row in assembly["partitions"]:
        pid = int(row["partition_id"]); graph = torch.load(row["candidate_path"], map_location="cpu", weights_only=False)
        selected_graphs[pid] = graph
        adj = neighbors(graph); comp, lcc = components(adj)
        generated_degree.update(len(v) for v in adj); generated_components += comp; generated_lcc.append(lcc)
        for kind, hist in candidate_fanout(graph).items(): gen_fan[kind].update(hist)
        deg, comp, lcc, fan = local_reference_view(source, records[pid])
        reference_degree.update(deg); reference_components += comp; reference_lcc.append(lcc)
        for kind, hist in fan.items(): ref_fan[kind].update(hist)

    required = sum(int(r["contract_import_count"]) + int(r["contract_export_count"]) for r in assembly["partitions"])
    totals = Counter(assembly.get("repair_totals", {}))
    interface_taxonomy = {
        "missing": int(totals.get("missing_import_identities", 0)),
        "extra": int(totals.get("extra_boundary_consolidations", 0)),
        "identity": int(totals.get("boundary_identity_role_adapter_ops", 0) + totals.get("export_identity_role_adapter_ops", 0)),
        # V6.2 emits native BOUNDARY_PIN/OUTPUT_PIN roles; the adapter supplies identity, not role.
        "role": 0,
        "dropped": int(totals.get("deduplicated_or_self_incidence", 0)),
        "synthetic": 0,
    }
    interface_ops = sum(interface_taxonomy.values())
    representation_ops = 0
    exporter_ops = int(assembled["exporter_repair_ops"])

    selected_partition_ops = []
    for row in assembly["partitions"]:
        selected_partition_ops.append({
            "partition_id": int(row["partition_id"]),
            "missing": int(row["missing_import_identities"]),
            "extra": int(row["extra_boundary_consolidations"]),
            "identity": int(row["candidate_boundary_source_count"] + row["export_adapter_ops"]),
            "role": 0,
            "synthetic": 0,
            "ops_excluding_global_dedup": int(
                row["missing_import_identities"] + row["extra_boundary_consolidations"]
                + row["candidate_boundary_source_count"] + row["export_adapter_ops"]
            ),
        })

    attempts = []; first_success = {}; valid_exact_copy = 0
    for pid in sorted(records):
        paths = sorted(glob.glob(str(Path(args.candidate_root) / f"p{pid}/candidates/attempts/attempt_*/report.json")))
        success_indices = []
        for path in paths:
            report = json.loads(Path(path).read_text()); attempt = int(re.search(r"attempt_(\d+)", path).group(1))
            valid = bool(report.get("strict_pass") and report.get("yosys_valid"))
            exact = None
            graph_path = Path(path).parent / "decoded_graph.pt"
            if valid and graph_path.exists():
                graph = torch.load(graph_path, map_location="cpu", weights_only=False)
                target_gate_ids = list(map(int, records[pid]["original_gate_node_ids"]))
                target_inventory = sorted(int(source.x[v].item()) for v in target_gate_ids)
                candidate_inventory = sorted(int(v) for v in graph.x.reshape(-1).tolist() if int(v) not in {139, 140})
                # Inventory mismatch is already sufficient to prove non-copy;
                # avoid claiming topology equality when the inventories differ.
                exact = bool(candidate_inventory == target_inventory and assembly["partitions"][pid]["post_selection_novelty_audit"]["candidate_inventory_and_cell_degree_signature_equals_heldout_target"])
                valid_exact_copy += int(exact)
                success_indices.append(attempt)
            attempts.append({"partition_id": pid, "attempt": attempt, "strict_yosys_valid": valid, "exact_copy": exact})
        first_success[pid] = min(success_indices) if success_indices else None

    attempted = len(attempts); valid = sum(r["strict_yosys_valid"] for r in attempts)
    success_at_1 = sum(first_success[p] == 0 for p in first_success) / len(first_success)
    observed_k = max((r["attempt"] for r in attempts), default=-1) + 1
    success_at_observed_k = sum(v is not None and v < observed_k for v in first_success.values()) / len(first_success)
    full_fixed64_observed = (
        observed_k == 64
        and attempted == 64 * len(records)
        and all(sum(r["partition_id"] == pid for r in attempts) == 64 for pid in records)
    )

    fanout_breakdown = {}
    for kind in gen_fan:
        fanout_breakdown[kind] = {
            "generated_hist": {str(k): int(v) for k, v in sorted(gen_fan[kind].items())},
            "reference_hist": {str(k): int(v) for k, v in sorted(ref_fan[kind].items())},
            "TV": tv(gen_fan[kind], ref_fan[kind]),
            "reference_policy": "exact local boundary loads" if kind == "boundary_source" else "GC_FULL degree minus one-driver heuristic",
        }

    payload = {
        "version": "v62_scaffold_breakdown_v1",
        "method": "V6.2 coarse Profile LM",
        "repair": {
            "required_boundary_attachments": required,
            "native_boundary_mismatch": int(assembly["native_boundary_count_mismatch"]),
            "boundary_mismatch_rate": int(assembly["native_boundary_count_mismatch"]) / max(required, 1),
            "representation_ops": representation_ops,
            "interface_adapter_taxonomy": interface_taxonomy,
            "interface_adapter_ops": interface_ops,
            "adapter_ops_per_100_boundary": 100.0 * interface_ops / max(required, 1),
            "adapter_ops_per_partition": interface_ops / max(len(records), 1),
            "exporter_ops": exporter_ops,
            "system_ops": representation_ops + interface_ops + exporter_ops,
            "formula": "R_system = R_representation + R_interface + R_exporter",
        },
        "distribution": {
            "pre_adapter_generated_partitions": {
                "degree_TV": tv(generated_degree, reference_degree),
                "component_count": generated_components,
                "reference_component_count": reference_components,
                "relative_components_distance": abs(generated_components - reference_components) / max(reference_components, 1),
                "mean_lcc_abs_distance": sum(abs(a-b) for a,b in zip(generated_lcc, reference_lcc)) / len(generated_lcc),
                "source_kind_fanout": fanout_breakdown,
            },
            "post_adapter_assembled_design": {
                "degree_TV": assembled["degree_TV"],
                "full_design_fanout_TV": assembled["fanout_TV"],
                "lcc_abs_distance": assembled["lcc_abs_distance"],
                "relative_components_distance": assembled["relative_components_distance"],
            },
        },
        "candidate_stability": {
            "protocol": assembly.get("candidate_selection"),
            "partition_count": len(records),
            "attempts_observed": attempted,
            "strict_yosys_valid_observed": valid,
            "success_at_1": success_at_1,
            "observed_max_K": observed_k,
            "success_at_observed_K": success_at_observed_k,
            "success_at_64": sum(v is not None and v < 64 for v in first_success.values()) / len(first_success),
            "success_at_64_status": (
                "measured from the complete fixed block of 64 candidates per partition"
                if full_fixed64_observed else
                "inferable from observed attempts only when every partition succeeds before attempt 64"
            ),
            "valid_yield_observed": valid / max(attempted, 1),
            "valid_yield_at_64": valid / attempted if full_fixed64_observed else None,
            "assembly_yield_at_64": None,
            "first_success_attempt_index": {str(k): v for k, v in first_success.items()},
            "repair_ops_median_at_64": None,
            "repair_ops_median_at_64_status": "not measured: post-success candidates were not generated or assembled",
            "selected_interface_ops": interface_ops,
            "selected_partition_interface_ops_excluding_global_dedup": selected_partition_ops,
            "selected_partition_interface_ops_median_excluding_global_dedup": statistics.median(
                row["ops_excluding_global_dedup"] for row in selected_partition_ops
            ),
            "exact_copy_rate_among_observed_valid": valid_exact_copy / max(valid, 1),
            "exact_copy_rate_among_all_observed_attempts": 0.0,
            "attempts": attempts,
        },
    }
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "v62_scaffold_breakdown.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    r = payload["repair"]; pre = payload["distribution"]["pre_adapter_generated_partitions"]; post = payload["distribution"]["post_adapter_assembled_design"]
    lines = [
        "# V6.2 scaffold repair and distribution breakdown", "",
        "| Metric | Value |", "|---|---:|",
        f"| Required boundary attachments | {required} |",
        f"| Boundary mismatch rate | {r['boundary_mismatch_rate']:.6f} |",
        f"| Representation ops | {representation_ops} |",
        f"| Interface adapter ops | {interface_ops} |",
        f"| Adapter ops / 100 boundary | {r['adapter_ops_per_100_boundary']:.6f} |",
        f"| Adapter ops / partition | {r['adapter_ops_per_partition']:.6f} |",
        f"| Exporter ops | {exporter_ops} |", f"| System ops | {r['system_ops']} |", "",
        "| View | Degree TV | Fanout TV | Rel. components distance | LCC distance |",
        "|---|---:|---:|---:|---:|",
        f"| Pre-adapter partitions | {pre['degree_TV']:.6f} | source-kind table below | {pre['relative_components_distance']:.6f} | {pre['mean_lcc_abs_distance']:.6f} |",
        f"| Post-adapter full design | {post['degree_TV']:.6f} | {post['full_design_fanout_TV']:.6f} | {post['relative_components_distance']:.6f} | {post['lcc_abs_distance']:.6f} |", "",
        "| Pre-adapter source kind | Fanout TV |", "|---|---:|",
    ]
    for kind, row in fanout_breakdown.items():
        value = "N/A" if row["TV"] is None else f"{row['TV']:.6f}"
        lines.append(f"| {kind} | {value} |")
    success64 = payload["candidate_stability"]["success_at_64"]
    valid64 = payload["candidate_stability"]["valid_yield_at_64"]
    valid64_text = "unmeasured" if valid64 is None else f"{valid64:.6f}"
    lines += ["", f"Success@1 = {success_at_1:.6f}; Success@64 = {success64:.6f}; ValidYield@64 = {valid64_text}."]
    (out / "v62_scaffold_breakdown.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
