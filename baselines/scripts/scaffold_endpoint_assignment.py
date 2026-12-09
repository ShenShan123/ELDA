#!/usr/bin/env python3
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def _target_counts(record: dict[str, Any]) -> tuple[int, int, int]:
    load = int(record.get("netlist_local_load_gate_count", 0) or 0)
    driver = int(record.get("netlist_local_driver_gate_count", 0) or 0)
    inout = int(record.get("netlist_local_inout_gate_count", 0) or 0)
    return load + inout, driver + inout, load + driver + inout


def _generated_counts(graph: Any, node: int) -> tuple[int, int, int, bool]:
    role = getattr(graph, "edge_role", None)
    role_available = bool(role is not None and role.numel() == graph.edge_index.size(1))
    counts = Counter()
    neighbors = set()
    roles = role.reshape(-1).tolist() if role_available else []
    for edge_id, (src, dst) in enumerate(graph.edge_index.t().tolist()):
        src, dst = int(src), int(dst)
        if src == node:
            neighbors.add(dst)
            if role_available:
                counts[int(roles[edge_id])] += 1
        elif dst == node:
            neighbors.add(src)
            if role_available:
                counts[int(roles[edge_id])] += 1
    return int(counts[1]), int(counts[2]), len(neighbors), role_available


def _undirected_neighbors(graph: Any) -> list[set[int]]:
    neighbors = [set() for _ in range(int(graph.num_nodes))]
    for src, dst in graph.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src != dst and 0 <= src < len(neighbors) and 0 <= dst < len(neighbors):
            neighbors[src].add(dst)
            neighbors[dst].add(src)
    return neighbors


def _component_ids(neighbors: list[set[int]]) -> list[int]:
    component = [-1] * len(neighbors)
    next_id = 0
    for start in range(len(neighbors)):
        if component[start] >= 0:
            continue
        stack = [start]
        component[start] = next_id
        while stack:
            node = stack.pop()
            for nxt in neighbors[node]:
                if component[nxt] < 0:
                    component[nxt] = next_id
                    stack.append(nxt)
        next_id += 1
    return component


def graph_component_ids(graph: Any) -> list[int]:
    return _component_ids(_undirected_neighbors(graph))


def assign_boundary_endpoints(
    graph: Any,
    generated_nodes: list[int],
    target_records: list[dict[str, Any]],
    *,
    use_roles: bool,
    capacity_aware: bool = False,
    target_importance: list[float] | None = None,
) -> dict[str, Any]:
    """Assign target endpoints to generated boundary nodes without node-order bias."""
    generated = [_generated_counts(graph, int(node)) for node in generated_nodes]
    targets = [_target_counts(record) for record in target_records]
    target_importance = (
        [max(float(value), 1.0) for value in target_importance]
        if target_importance is not None
        else [1.0 for _ in target_records]
    )
    if len(target_importance) != len(target_records):
        raise ValueError("target_importance must align with target_records")
    if not generated or not targets:
        return {
            "pairs": [],
            "unmatched_generated_nodes": list(map(int, generated_nodes)),
            "unmatched_target_indices": list(range(len(target_records))),
            "assignment_cost": 0.0,
            "role_alignment_ops": 0,
            "incidence_alignment_ops": 0,
            "role_metadata_available": bool(generated and generated[0][3]),
            "fanout_capacity_violation_count": 0,
            "fanout_capacity_overflow_total": 0,
        }

    cost = np.zeros((len(targets), len(generated)), dtype=np.float64)
    for target_idx, (target_load, target_driver, target_degree) in enumerate(targets):
        for generated_idx, (gen_load, gen_driver, gen_degree, role_available) in enumerate(generated):
            incidence = abs(gen_degree - target_degree)
            role_cost = abs(gen_load - target_load) + abs(gen_driver - target_driver)
            # Full-design assembly first preserves endpoint incidence. Native
            # roles refine equal/near-equal incidence matches without trading
            # away many scaffold connections.
            role_tiebreak = role_cost if use_roles and role_available else 0
            effective_load = gen_load if use_roles and role_available else gen_degree
            capacity = target_load if use_roles and role_available else target_degree
            capacity_overflow = max(0, effective_load - capacity) if capacity_aware else 0
            mismatch_cost = (
                100.0 * float(capacity_overflow)
                + float(incidence)
                + 0.05 * float(role_tiebreak)
            )
            # Mismatching a high-connectivity cut group affects multiple
            # partition pairs. Every target still receives at most one primary
            # generated boundary; only assignment quality is reweighted.
            cost[target_idx, generated_idx] = (
                float(target_importance[target_idx]) * mismatch_cost
                + 1e-9 * generated_idx
            )
    target_indices, generated_indices = linear_sum_assignment(cost)
    pairs = []
    role_ops = 0
    incidence_ops = 0
    capacity_violations = 0
    capacity_overflow_total = 0
    for target_idx, generated_idx in zip(target_indices.tolist(), generated_indices.tolist()):
        target_load, target_driver, target_degree = targets[target_idx]
        gen_load, gen_driver, gen_degree, role_available = generated[generated_idx]
        role_mismatch = (
            abs(gen_load - target_load) + abs(gen_driver - target_driver)
            if use_roles and role_available
            else 0
        )
        incidence_mismatch = abs(gen_degree - target_degree)
        effective_load = gen_load if use_roles and role_available else gen_degree
        capacity = target_load if use_roles and role_available else target_degree
        capacity_overflow = max(0, effective_load - capacity) if capacity_aware else 0
        capacity_violations += int(capacity_overflow > 0)
        capacity_overflow_total += int(capacity_overflow)
        role_ops += role_mismatch
        incidence_ops += incidence_mismatch
        pairs.append({
            "target_index": int(target_idx),
            "generated_index": int(generated_idx),
            "generated_node": int(generated_nodes[generated_idx]),
            "target_degree": int(target_degree),
            "generated_degree": int(gen_degree),
            "role_alignment_ops": int(role_mismatch),
            "incidence_alignment_ops": int(incidence_mismatch),
            "fanout_capacity_overflow": int(capacity_overflow),
        })
    matched_generated = set(generated_indices.tolist())
    matched_targets = set(target_indices.tolist())
    return {
        "pairs": sorted(pairs, key=lambda row: row["target_index"]),
        "unmatched_generated_nodes": [
            int(node) for idx, node in enumerate(generated_nodes) if idx not in matched_generated
        ],
        "unmatched_target_indices": [idx for idx in range(len(target_records)) if idx not in matched_targets],
        "assignment_cost": float(cost[target_indices, generated_indices].sum()),
        "role_alignment_ops": int(role_ops),
        "incidence_alignment_ops": int(incidence_ops),
        "role_metadata_available": bool(generated and generated[0][3]),
        "fanout_capacity_violation_count": int(capacity_violations),
        "fanout_capacity_overflow_total": int(capacity_overflow_total),
    }


def assign_extra_boundaries_many_to_one(
    graph: Any,
    generated_nodes: list[int],
    target_records: list[dict[str, Any]],
    *,
    use_roles: bool,
) -> dict[str, Any]:
    """Map extra generated boundaries to their nearest target, allowing reuse."""
    generated = [_generated_counts(graph, int(node)) for node in generated_nodes]
    targets = [_target_counts(record) for record in target_records]
    pairs = []
    role_ops = 0
    incidence_ops = 0
    if not targets:
        return {
            "pairs": pairs,
            "role_alignment_ops": 0,
            "incidence_alignment_ops": 0,
            "role_metadata_available": bool(generated and generated[0][3]),
        }
    for generated_idx, (gen_load, gen_driver, gen_degree, role_available) in enumerate(generated):
        ranked = []
        for target_idx, (target_load, target_driver, target_degree) in enumerate(targets):
            incidence = abs(gen_degree - target_degree)
            role = (
                abs(gen_load - target_load) + abs(gen_driver - target_driver)
                if use_roles and role_available
                else 0
            )
            ranked.append((float(incidence) + 0.05 * float(role), target_idx, incidence, role))
        _score, target_idx, incidence, role = min(ranked)
        role_ops += int(role)
        incidence_ops += int(incidence)
        pairs.append({
            "target_index": int(target_idx),
            "generated_index": int(generated_idx),
            "generated_node": int(generated_nodes[generated_idx]),
            "target_degree": int(targets[target_idx][2]),
            "generated_degree": int(gen_degree),
            "role_alignment_ops": int(role),
            "incidence_alignment_ops": int(incidence),
        })
    return {
        "pairs": pairs,
        "role_alignment_ops": int(role_ops),
        "incidence_alignment_ops": int(incidence_ops),
        "role_metadata_available": bool(generated and generated[0][3]),
    }


def assign_extra_boundaries_constrained(
    graph: Any,
    generated_nodes: list[int],
    target_records: list[dict[str, Any]],
    *,
    primary_pairs: list[dict[str, Any]],
    use_roles: bool,
    target_component_ids: list[int] | None = None,
    target_importance: list[float] | None = None,
) -> dict[str, Any]:
    """Many-to-one assignment with component, collision, and fanout guards."""
    neighbors = _undirected_neighbors(graph)
    components = _component_ids(neighbors)
    targets = [_target_counts(record) for record in target_records]
    target_component_ids = (
        list(target_component_ids)
        if target_component_ids is not None
        else [0 for _ in target_records]
    )
    target_importance = (
        [max(float(value), 1.0) for value in target_importance]
        if target_importance is not None
        else [1.0 for _ in target_records]
    )
    if len(target_importance) != len(target_records):
        raise ValueError("target_importance must align with target_records")
    target_used_load = Counter()
    target_neighbor_cells: list[set[int]] = [set() for _ in target_records]
    generated_component_targets: dict[int, set[int]] = {}

    def generated_load_and_cells(node: int) -> tuple[int, set[int]]:
        load, _driver, degree, role_available = _generated_counts(graph, node)
        return (load if use_roles and role_available else degree), set(neighbors[node])

    for pair in primary_pairs:
        target_idx = int(pair["target_index"])
        node = int(pair["generated_node"])
        load, cells = generated_load_and_cells(node)
        target_used_load[target_idx] += int(load)
        target_neighbor_cells[target_idx].update(cells)
        generated_component_targets.setdefault(components[node], set()).add(
            int(target_component_ids[target_idx])
        )

    ordered_nodes = sorted(
        map(int, generated_nodes),
        key=lambda node: (
            int(bool(generated_component_targets.get(components[node]))),
            components[node],
            node,
        ),
    )
    pairs = []
    role_ops = incidence_ops = 0
    fallback_count = collision_violation_count = fanout_violation_count = 0
    component_violation_count = 0
    for node in ordered_nodes:
        gen_load, gen_driver, gen_degree, role_available = _generated_counts(graph, node)
        effective_load, cells = generated_load_and_cells(node)
        anchored_components = generated_component_targets.get(components[node], set())
        ranked = []
        for target_idx, (target_load, target_driver, target_degree) in enumerate(targets):
            incidence = abs(gen_degree - target_degree)
            role = (
                abs(gen_load - target_load) + abs(gen_driver - target_driver)
                if use_roles and role_available
                else 0
            )
            collision = bool(cells & target_neighbor_cells[target_idx])
            max_fanout = max(int(target_load), 0) if use_roles and role_available else max(int(target_degree), 0)
            fanout_overflow = max(0, target_used_load[target_idx] + effective_load - max_fanout)
            component_mismatch = bool(
                anchored_components
                and int(target_component_ids[target_idx]) not in anchored_components
            )
            hard_violations = int(collision) + int(fanout_overflow > 0) + int(component_mismatch)
            score = (
                1000.0 * hard_violations
                + 100.0 * float(fanout_overflow)
                + float(incidence)
                + 0.05 * float(role)
                - 1e-3 * float(target_importance[target_idx])
                + 1e-9 * target_idx
            )
            ranked.append((score, target_idx, incidence, role, collision, fanout_overflow, component_mismatch))
        if not ranked:
            continue
        score, target_idx, incidence, role, collision, fanout_overflow, component_mismatch = min(ranked)
        used_fallback = score >= 1000.0
        fallback_count += int(used_fallback)
        collision_violation_count += int(collision)
        fanout_violation_count += int(fanout_overflow > 0)
        component_violation_count += int(component_mismatch)
        role_ops += int(role)
        incidence_ops += int(incidence)
        target_used_load[target_idx] += int(effective_load)
        target_neighbor_cells[target_idx].update(cells)
        generated_component_targets.setdefault(components[node], set()).add(
            int(target_component_ids[target_idx])
        )
        pairs.append({
            "target_index": int(target_idx),
            "generated_node": int(node),
            "target_degree": int(targets[target_idx][2]),
            "generated_degree": int(gen_degree),
            "role_alignment_ops": int(role),
            "incidence_alignment_ops": int(incidence),
            "same_cell_collision": bool(collision),
            "fanout_overflow": int(fanout_overflow),
            "scaffold_component_mismatch": bool(component_mismatch),
            "fallback_used": bool(used_fallback),
        })
    return {
        "pairs": pairs,
        "role_alignment_ops": int(role_ops),
        "incidence_alignment_ops": int(incidence_ops),
        "fallback_count": int(fallback_count),
        "same_cell_collision_violation_count": int(collision_violation_count),
        "fanout_violation_count": int(fanout_violation_count),
        "scaffold_component_violation_count": int(component_violation_count),
        "generated_component_count": len(set(components)),
        "anchored_generated_component_count": len(generated_component_targets),
        "role_metadata_available": bool(generated_nodes and _generated_counts(graph, int(generated_nodes[0]))[3]),
    }
