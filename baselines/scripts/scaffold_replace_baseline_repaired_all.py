#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)
DEFAULT_OUT = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/full_design_stitch/"
    "verilog_axi_axi_axil_adapter/baseline_repaired_scaffold_all16"
)
DEFAULT_VISIBLE_TABLE_ROOT = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/"
    "scaffold_reuse_tables_verilog_axi_axi_axil_adapter_all16_best7_multioutput"
)
DEFAULT_MAPPING = Path(
    "/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/"
    "mapping_v61.txt"
)
DATA_TOOLS = Path("/path/to/elda_data/tools")
if str(DATA_TOOLS) not in sys.path:
    sys.path.insert(0, str(DATA_TOOLS))

from circuit_kahypar.pin_spec_table import CellPinSpecTable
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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise TypeError(f"expected dict manifest: {path}")
    return obj


def edge_set(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    return {tuple(map(int, item)) for item in edge_index.t().tolist()}


def load_label_to_cell(path: Path) -> dict[int, str]:
    text = path.read_text(encoding="utf-8")
    return {
        int(label): str(cell)
        for cell, label in re.findall(r"['\"]([^'\"]+)['\"]\s*:\s*(\d+)", text)
    }


def load_pin_arities(label_to_cell: dict[int, str]) -> dict[int, tuple[int, int]]:
    table = CellPinSpecTable(allow_fallback=True)
    table.pre_register_cells(label_to_cell.values())
    arities = {}
    for label, cell in label_to_cell.items():
        spec = table.get_cell_pin_spec(cell)
        arities[int(label)] = (len(spec.inputs), max(1, len(spec.outputs)))
    return arities


def load_pin_names(label_to_cell: dict[int, str]) -> dict[int, tuple[list[str], list[str]]]:
    table = CellPinSpecTable(allow_fallback=True)
    table.pre_register_cells(label_to_cell.values())
    return {
        int(label): (
            [str(pin) for pin in table.get_cell_pin_spec(cell).inputs],
            [str(pin) for pin in table.get_cell_pin_spec(cell).outputs] or ["__UNKNOWN__"],
        )
        for label, cell in label_to_cell.items()
    }


def load_visible_table_descriptors(root: Path) -> dict[int, dict[str, Any]]:
    descriptors = {}
    for payload_path in sorted(root.glob("p*/free_run/attempts/attempt_0000/payload.json")):
        partition_id = int(payload_path.parts[-5][1:])
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        cells = list(payload["cells"])
        demands = list(payload["demands"])
        sources = list(payload["sources"])
        descriptors[partition_id] = {
            "cell_count": len(cells),
            "cell_type_hist": Counter(str(cell["cell_type"]) for cell in cells),
            "demand_count": len(demands),
            "demand_pin_hist": Counter(str(demand["load_pin"]) for demand in demands),
            "source_count": len(sources),
            "source_output_pin_hist": Counter(
                str(source["source_pin"])
                for source in sources
                if source["source_kind"] == "CELL_OUTPUT"
            ),
            "source_budget_hist": Counter(int(source["max_fanout"]) for source in sources),
            "boundary_count": sum(source["source_kind"] == "BOUNDARY_SOURCE" for source in sources),
        }
    return descriptors


def as_graph_from_json(path: Path) -> Data:
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = [int(v) for v in payload.get("nodes", [])]
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    node_types = payload.get("node_types") or payload.get("labels") or payload.get("x")
    if node_types is None:
        labels = [0 for _ in nodes]
    else:
        labels = [int(v) for v in node_types]
        if len(labels) != len(nodes):
            labels = (labels + [0] * len(nodes))[: len(nodes)]
    edges = []
    for raw in payload.get("edges", []):
        if len(raw) < 2:
            continue
        src, dst = int(raw[0]), int(raw[1])
        if src in node_to_idx and dst in node_to_idx:
            edges.append((node_to_idx[src], node_to_idx[dst]))
    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    return Data(x=torch.tensor(labels, dtype=torch.long).reshape(-1, 1), edge_index=edge_index)


def load_candidate(path: Path) -> Data:
    if path.suffix == ".pt":
        graph = torch.load(path, map_location="cpu", weights_only=False)
        if not hasattr(graph, "x") or not hasattr(graph, "edge_index"):
            raise TypeError(f"not a graph-like pt: {path}")
        x = graph.x.reshape(-1, 1).to(torch.long)
        return Data(x=x, edge_index=graph.edge_index.to(torch.long))
    if path.suffix == ".json":
        return as_graph_from_json(path)
    raise ValueError(f"unsupported candidate file: {path}")


def collect_candidates(model: str) -> list[Path]:
    base = Path("/path/to/eda_synthesis_baselines/results")
    if model == "autograph":
        return sorted(
            (base / "autograph_native/phase4_full_labeled_llama_s_max2048_bf16_nw8_cyfix_v4/raw_outputs").glob(
                "*_graph.pt"
            )
        )
    if model == "g2pt":
        return sorted(
            (base / "g2pt/phase6_full_labeled_e25_v2_best_resample1024/decoded_graphs").glob(
                "*.json"
            )
        )
    if model == "digress":
        return sorted(
            (base / "digress/phase9_full_optional_e20_epoch12/decoded_graphs").glob("*.json")
        )
    raise ValueError(f"unknown model: {model}")


def graph_profile(
    graph: Data,
    net_id: int,
    boundary_stub_id: int,
    pin_arities: dict[int, tuple[int, int]],
    pin_names: dict[int, tuple[list[str], list[str]]],
) -> dict[str, Any]:
    labels = [int(v) for v in graph.x.reshape(-1).tolist()]
    hist = Counter(labels)
    cell_hist = Counter(label for label in labels if label in pin_arities)
    degree = torch.bincount(graph.edge_index.reshape(-1), minlength=graph.num_nodes)
    boundary_count = int(hist.get(boundary_stub_id, 0))
    neighbors = [set() for _ in labels]
    for src, dst in graph.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if 0 <= src < len(labels) and 0 <= dst < len(labels) and src != dst:
            neighbors[src].add(dst)
            neighbors[dst].add(src)
    source_budget_hist = Counter(
        max(0, len(neighbors[idx]) - 1)
        for idx, label in enumerate(labels)
        if label in {net_id, boundary_stub_id}
    )
    demand_pin_hist = Counter()
    source_output_pin_hist = Counter()
    for label, count in cell_hist.items():
        inputs, outputs = pin_names[label]
        demand_pin_hist.update({pin: int(count) for pin in inputs})
        source_output_pin_hist.update({pin: int(count) for pin in outputs})
    return {
        "nodes": int(graph.num_nodes),
        "edges": int(graph.edge_index.size(1)),
        "hist": hist,
        "cell_count": int(sum(cell_hist.values())),
        "cell_hist": cell_hist,
        "demand_count": int(sum(pin_arities[label][0] * count for label, count in cell_hist.items())),
        "cell_output_source_count": int(sum(pin_arities[label][1] * count for label, count in cell_hist.items())),
        "source_count": int(sum(pin_arities[label][1] * count for label, count in cell_hist.items()) + boundary_count),
        "secondary_output_source_count": int(sum((pin_arities[label][1] - 1) * count for label, count in cell_hist.items())),
        "boundary_count": boundary_count,
        "source_budget_hist": source_budget_hist,
        "demand_pin_hist": demand_pin_hist,
        "source_output_pin_hist": source_output_pin_hist,
        "net_count": int(hist.get(net_id, 0)),
        "degree": degree,
    }


def target_profile(
    source: Data,
    record: dict[str, Any],
    pin_arities: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    nodes = set(map(int, record["original_gate_node_ids"])) | set(
        map(int, record["internal_net_node_ids"])
    )
    labels = [int(source.x[int(idx)].item()) for idx in nodes]
    cell_labels = [int(source.x[int(idx)].item()) for idx in record["original_gate_node_ids"]]
    cell_hist = Counter(label for label in cell_labels if label in pin_arities)
    internal_edges = 0
    incident_edges = 0
    for src, dst in source.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src in nodes and dst in nodes:
            internal_edges += 1
        if src in nodes or dst in nodes:
            incident_edges += 1
    boundary_count = len(record["boundary_records"])
    cell_output_source_count = int(sum(
        pin_arities[label][1] * count for label, count in cell_hist.items()
    ))
    return {
        "nodes": len(nodes),
        "internal_edges": internal_edges,
        "incident_edges": incident_edges,
        "hist": Counter(labels),
        "cell_count": int(sum(cell_hist.values())),
        "cell_hist": cell_hist,
        "demand_count": int(sum(pin_arities[label][0] * count for label, count in cell_hist.items())),
        "cell_output_source_count": cell_output_source_count,
        "source_count": int(cell_output_source_count + boundary_count),
        "secondary_output_source_count": int(cell_output_source_count - sum(cell_hist.values())),
        "boundary_count": boundary_count,
        "boundary_role_hist": Counter(
            str(item.get("netlist_role", "unknown"))
            for item in record["boundary_records"]
        ),
    }


def derived_visible_target(
    source: Data,
    record: dict[str, Any],
    pin_arities: dict[int, tuple[int, int]],
    pin_names: dict[int, tuple[list[str], list[str]]],
) -> dict[str, Any]:
    target = target_profile(source, record, pin_arities)
    demand_pin_hist = Counter()
    output_pin_hist = Counter()
    for label, count in target["cell_hist"].items():
        inputs, outputs = pin_names[label]
        demand_pin_hist.update({pin: int(count) for pin in inputs})
        output_pin_hist.update({pin: int(count) for pin in outputs})
    boundary_budget = Counter(
        int(item.get("netlist_local_load_gate_count", 0) or 0)
        + int(item.get("netlist_local_driver_gate_count", 0) or 0)
        + int(item.get("netlist_local_inout_gate_count", 0) or 0)
        for item in record.get("boundary_records", [])
    )
    target.update({
        "source_budget_hist": boundary_budget,
        "demand_pin_hist": demand_pin_hist,
        "source_output_pin_hist": output_pin_hist,
    })
    return target


def apply_visible_override(target: dict[str, Any], visible: dict[str, Any] | None) -> dict[str, Any]:
    if visible is None:
        return target
    target.update({
        "cell_count": int(visible["cell_count"]),
        "demand_count": int(visible["demand_count"]),
        "source_count": int(visible["source_count"]),
        "boundary_count": int(visible["boundary_count"]),
        "source_budget_hist": Counter(visible["source_budget_hist"]),
        "demand_pin_hist": Counter(visible["demand_pin_hist"]),
        "source_output_pin_hist": Counter(visible["source_output_pin_hist"]),
    })
    return target


def hist_l1(left: Counter, right: Counter) -> float:
    lt = sum(left.values()) or 1
    rt = sum(right.values()) or 1
    keys = set(left) | set(right)
    return sum(abs(left[k] / lt - right[k] / rt) for k in keys)


def table_aware_score(profile: dict[str, Any], target: dict[str, Any]) -> tuple[float, dict[str, float]]:
    components = {
        "cell_count_relative_error": abs(profile["cell_count"] - target["cell_count"]) / max(target["cell_count"], 1),
        "cell_type_hist_l1": hist_l1(profile["cell_hist"], target["cell_hist"]),
        "demand_count_relative_error": abs(profile["demand_count"] - target["demand_count"]) / max(target["demand_count"], 1),
        "source_count_relative_error": abs(profile["source_count"] - target["source_count"]) / max(target["source_count"], 1),
        "boundary_count_relative_error": abs(profile["boundary_count"] - target["boundary_count"]) / max(target["boundary_count"], 1),
        "node_count_relative_error": abs(profile["nodes"] - target["nodes"]) / max(target["nodes"], 1),
        "edge_count_relative_error": abs(profile["edges"] - target["incident_edges"]) / max(target["incident_edges"], 1),
        "source_budget_hist_l1": hist_l1(profile["source_budget_hist"], target["source_budget_hist"]),
        "demand_pin_hist_l1": hist_l1(profile["demand_pin_hist"], target["demand_pin_hist"]),
        "source_output_pin_hist_l1": hist_l1(profile["source_output_pin_hist"], target["source_output_pin_hist"]),
    }
    score = (
        components["cell_count_relative_error"]
        + 0.75 * components["cell_type_hist_l1"]
        + 0.5 * components["demand_count_relative_error"]
        + 0.5 * components["source_count_relative_error"]
        + 0.5 * components["boundary_count_relative_error"]
        + 0.25 * components["node_count_relative_error"]
        + 0.1 * components["edge_count_relative_error"]
        + 0.25 * components["source_budget_hist_l1"]
        + 0.25 * components["demand_pin_hist_l1"]
        + 0.25 * components["source_output_pin_hist_l1"]
    )
    return float(score), components


def select_candidates(
    source: Data,
    records: list[dict[str, Any]],
    candidate_paths: list[Path],
    *,
    net_id: int,
    boundary_stub_id: int,
    pin_arities: dict[int, tuple[int, int]],
    pin_names: dict[int, tuple[list[str], list[str]]],
    visible_tables: dict[int, dict[str, Any]],
    forced_paths: dict[int, Path] | None = None,
) -> dict[int, tuple[Path, Data, dict[str, Any], float]]:
    loaded: list[tuple[Path, Data, dict[str, Any]]] = []
    # A fixed external selection manifest already determines the candidates.
    # Loading the entire 1024-candidate pool again for every scaffold is both
    # unnecessary and prohibitively expensive for multi-design audits.
    paths_to_load = (
        sorted(set(forced_paths.values()))
        if forced_paths is not None
        else candidate_paths
    )
    for path in paths_to_load:
        try:
            graph = load_candidate(path)
        except Exception:
            continue
        if int(graph.num_nodes) <= 0:
            continue
        loaded.append((path, graph, graph_profile(graph, net_id, boundary_stub_id, pin_arities, pin_names)))
    if not loaded:
        raise RuntimeError("no usable candidates")

    selected: dict[int, tuple[Path, Data, dict[str, Any], float]] = {}
    if forced_paths is not None:
        by_path = {path.resolve(): (path, graph, profile) for path, graph, profile in loaded}
        for record in records:
            partition_id = int(record["partition_id"])
            requested = forced_paths[partition_id].resolve()
            if requested not in by_path:
                raise KeyError(f"forced candidate was not loaded: {requested}")
            path, graph, profile = by_path[requested]
            target = apply_visible_override(
                derived_visible_target(source, record, pin_arities, pin_names),
                visible_tables.get(partition_id),
            )
            selected[partition_id] = (path, graph, profile, table_aware_score(profile, target)[0])
        return selected
    used: set[Path] = set()
    for record in sorted(records, key=lambda row: int(row["partition_id"])):
        target = derived_visible_target(source, record, pin_arities, pin_names)
        visible = visible_tables.get(int(record["partition_id"]))
        target = apply_visible_override(target, visible)
        best = None
        for path, graph, profile in loaded:
            if path in used and len(used) < len(loaded):
                continue
            score, _components = table_aware_score(profile, target)
            if best is None or score < best[-1]:
                best = (path, graph, profile, float(score))
        assert best is not None
        used.add(best[0])
        selected[int(record["partition_id"])] = best
    return selected


def replace_all_baseline(
    manifest: dict[str, Any],
    model: str,
    *,
    net_id: int,
    boundary_stub_id: int,
    label_to_cell: dict[int, str],
    pin_arities: dict[int, tuple[int, int]],
    pin_names: dict[int, tuple[list[str], list[str]]],
    visible_tables: dict[int, dict[str, Any]],
    forced_paths: dict[int, Path] | None = None,
    extra_boundary_policy: str = "drop",
    missing_boundary_policy: str = "one_to_many_adapter",
    source_metadata_mode: str = "contract",
    mapping_path: Path = DEFAULT_MAPPING,
    contract_cache_dir: Path = Path(
        "/path/to/eda_synthesis_baselines/results/source_net_v61/full_design_stitch/scaffold_contract_cache"
    ),
) -> tuple[Data, dict[str, Any]]:
    source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    if source_metadata_mode == "contract":
        source_roles, source_pins, source_pin_names, source_metadata_report = restore_source_edge_metadata(
            source,
            design_id=str(manifest["design_id"]),
            source_graph_path=Path(manifest["source_graph_path"]),
            mapping_path=mapping_path,
            cache_dir=contract_cache_dir,
        )
    else:
        source_roles = torch.zeros(source.edge_index.size(1), dtype=torch.long)
        source_pins = torch.full((source.edge_index.size(1),), -1, dtype=torch.long)
        source_pin_names = []
        source_metadata_report = {"method": "disabled", "graph_match_ok": False}
    source_component_ids = graph_component_ids(source)
    records = sorted(manifest["partition_records"], key=lambda row: int(row["partition_id"]))
    candidates = collect_candidates(model)
    selected = select_candidates(
        source, records, candidates,
        net_id=net_id,
        boundary_stub_id=boundary_stub_id,
        pin_arities=pin_arities,
        pin_names=pin_names,
        visible_tables=visible_tables,
        forced_paths=forced_paths,
    )

    remove_original: set[int] = set()
    for record in records:
        remove_original.update(map(int, record["original_gate_node_ids"]))
        remove_original.update(map(int, record["internal_net_node_ids"]))

    labels: list[float] = []
    origins: list[str] = []
    old_to_new: dict[int, int] = {}

    def add_node(label: float, origin: str) -> int:
        idx = len(labels)
        labels.append(float(label))
        origins.append(origin)
        return idx

    for old_idx, label in enumerate(source.x.reshape(-1).tolist()):
        if int(old_idx) in remove_original:
            continue
        old_to_new[int(old_idx)] = add_node(float(label), f"source_keep:{old_idx}")

    source_attr = getattr(source, "edge_attr", None)
    if source_attr is not None and source_attr.numel() == source.edge_index.size(1):
        source_attr = source_attr.reshape(-1).to(torch.long)
    else:
        source_attr = None
    edges: list[tuple[int, int]] = []
    attrs: list[int] = []
    edge_roles: list[int] = []
    edge_pin_ids: list[int] = []
    for edge_id, (src, dst) in enumerate(source.edge_index.t().tolist()):
        src, dst = int(src), int(dst)
        if src in remove_original or dst in remove_original:
            continue
        edges.append((old_to_new[src], old_to_new[dst]))
        attrs.append(int(source_attr[edge_id].item()) if source_attr is not None else 0)
        edge_roles.append(int(source_roles[edge_id].item()))
        edge_pin_ids.append(int(source_pins[edge_id].item()))

    reports = []
    repair_totals = Counter()
    for record in records:
        pid = int(record["partition_id"])
        path, graph, profile, score = selected[pid]
        target_boundaries = sorted_target_boundaries(record)
        labels_raw = [int(v) for v in graph.x.reshape(-1).tolist()]
        boundary_nodes = sorted_generated_boundaries(graph, boundary_stub_id)
        non_boundary_nodes = [i for i in range(len(labels_raw)) if i not in set(boundary_nodes)]
        cell_nodes = [i for i in non_boundary_nodes if labels_raw[i] in pin_arities]
        degree = torch.bincount(graph.edge_index.reshape(-1), minlength=graph.num_nodes)
        anchors = sorted(cell_nodes, key=lambda idx: (-int(degree[idx].item()), idx))

        local: dict[int, int] = {}
        endpoint_assignment = assign_boundary_endpoints(
            graph,
            boundary_nodes,
            target_boundaries,
            use_roles=False,
            capacity_aware=(extra_boundary_policy == "merge_constrained"),
        )
        mapped_boundary = 0
        matched_target_indices: set[int] = set()
        for pair in endpoint_assignment["pairs"]:
            local_idx = int(pair["generated_node"])
            boundary = target_boundaries[int(pair["target_index"])]
            original_net = int(boundary["original_net_id"])
            if original_net in old_to_new:
                local[local_idx] = old_to_new[original_net]
                mapped_boundary += 1
                matched_target_indices.add(int(pair["target_index"]))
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
            if extra_boundary_policy == "merge_constrained":
                extra_assignment = assign_extra_boundaries_constrained(
                    graph,
                    list(endpoint_assignment["unmatched_generated_nodes"]),
                    target_boundaries,
                    primary_pairs=list(endpoint_assignment["pairs"]),
                    use_roles=False,
                    target_component_ids=[
                        int(source_component_ids[int(boundary["original_net_id"])])
                        for boundary in target_boundaries
                    ],
                )
            else:
                extra_assignment = assign_extra_boundaries_many_to_one(
                    graph,
                    list(endpoint_assignment["unmatched_generated_nodes"]),
                    target_boundaries,
                    use_roles=False,
                )
            for pair in extra_assignment["pairs"]:
                local_idx = int(pair["generated_node"])
                boundary = target_boundaries[int(pair["target_index"])]
                original_net = int(boundary["original_net_id"])
                if original_net in old_to_new:
                    local[local_idx] = old_to_new[original_net]
                    mapped_boundary += 1
        for local_idx in non_boundary_nodes:
            label = labels_raw[local_idx]
            if label == net_id:
                label = -1
            local[local_idx] = add_node(float(label), f"{model}_p{pid}:{path.name}:node:{local_idx}")

        dropped = 0
        for src, dst in graph.edge_index.t().tolist():
            src, dst = int(src), int(dst)
            if src not in local or dst not in local:
                dropped += 1
                continue
            edges.append((local[src], local[dst]))
            attrs.append(0)
            edge_roles.append(0)
            edge_pin_ids.append(-1)

        one_to_many_boundary_splits = 0
        for ordinal, boundary in enumerate(target_boundaries):
            original_net = int(boundary["original_net_id"])
            if (
                missing_boundary_policy != "one_to_many_adapter"
                or original_net not in old_to_new
                or not anchors
            ):
                continue
            if ordinal in matched_target_indices:
                continue
            anchor = anchors[ordinal % len(anchors)]
            if anchor in local:
                edges.append((old_to_new[original_net], local[anchor]))
                attrs.append(0)
                edge_roles.append(0)
                edge_pin_ids.append(-1)
                one_to_many_boundary_splits += 1

        extra_boundaries = max(0, len(boundary_nodes) - len(target_boundaries))
        missing_boundaries = max(0, len(target_boundaries) - len(matched_target_indices))
        repair_totals["dropped_incidence"] += dropped
        repair_totals["one_to_many_boundary_splits"] += one_to_many_boundary_splits
        repair_totals["missing_boundary_slots"] += missing_boundaries
        repair_totals["extra_boundary_stubs"] += extra_boundaries
        repair_totals["many_to_one_boundary_merges"] += len(extra_assignment["pairs"])
        repair_totals["primary_fanout_capacity_violations"] += int(
            endpoint_assignment.get("fanout_capacity_violation_count", 0)
        )
        repair_totals["primary_fanout_capacity_overflow"] += int(
            endpoint_assignment.get("fanout_capacity_overflow_total", 0)
        )
        repair_totals["constrained_merge_fallbacks"] += int(extra_assignment.get("fallback_count", 0))
        repair_totals["same_cell_collision_violations"] += int(
            extra_assignment.get("same_cell_collision_violation_count", 0)
        )
        repair_totals["fanout_limit_violations"] += int(
            extra_assignment.get("fanout_violation_count", 0)
        )
        repair_totals["scaffold_component_violations"] += int(
            extra_assignment.get("scaffold_component_violation_count", 0)
        )
        exact_visible = visible_tables.get(pid)
        visible_target = apply_visible_override(
            derived_visible_target(source, record, pin_arities, pin_names), exact_visible
        )
        _selection_score, selection_score_components = table_aware_score(
            profile, visible_target
        )
        reports.append({
            "partition_id": pid,
            "candidate_path": str(path),
            "selection_score": score,
            "selection_score_components": selection_score_components,
            "target_nodes": visible_target["nodes"],
            "candidate_nodes": profile["nodes"],
            "visible_table_target": {
                "cell_count": visible_target["cell_count"],
                "cell_type_hist": {
                    label_to_cell.get(int(label), str(label)): int(count)
                    for label, count in sorted(visible_target["cell_hist"].items())
                },
                "demand_count": visible_target["demand_count"],
                "cell_output_source_count": visible_target["cell_output_source_count"],
                "secondary_output_source_count": visible_target["secondary_output_source_count"],
                "source_count": visible_target["source_count"],
                "boundary_count": visible_target["boundary_count"],
                "boundary_role_hist": dict(visible_target["boundary_role_hist"]),
                "demand_pin_hist": dict(visible_target["demand_pin_hist"]),
                "source_output_pin_hist": dict(visible_target["source_output_pin_hist"]),
                "source_budget_hist": {
                    str(key): int(value) for key, value in visible_target["source_budget_hist"].items()
                },
            },
            "candidate_table_estimate": {
                "cell_count": profile["cell_count"],
                "demand_count": profile["demand_count"],
                "cell_output_source_count": profile["cell_output_source_count"],
                "secondary_output_source_count": profile["secondary_output_source_count"],
                "source_count": profile["source_count"],
                "boundary_count": profile["boundary_count"],
                "source_budget_hist": {
                    str(key): int(value) for key, value in profile["source_budget_hist"].items()
                },
            },
            "target_boundary_count": len(target_boundaries),
            "candidate_boundary_count": len(boundary_nodes),
            "mapped_boundary_count": mapped_boundary,
            "matched_target_boundary_count": len(matched_target_indices),
            "many_to_one_boundary_merge_count": len(extra_assignment["pairs"]),
            "extra_boundary_endpoint_assignment": extra_assignment,
            "one_to_many_boundary_split_count": one_to_many_boundary_splits,
            "dropped_incidence": dropped,
            "missing_boundary_slots": missing_boundaries,
            "extra_boundary_stubs": extra_boundaries,
            "boundary_endpoint_assignment": endpoint_assignment,
            "incidence_alignment_ops": int(endpoint_assignment["incidence_alignment_ops"]),
        })

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    hybrid = Data(
        x=torch.tensor(labels, dtype=source.x.dtype).reshape(-1, 1),
        edge_index=edge_index,
        edge_attr=torch.tensor(attrs, dtype=torch.long),
        edge_role=torch.tensor(edge_roles, dtype=torch.long),
        edge_pin_id=torch.tensor(edge_pin_ids, dtype=torch.long),
        pin_id_to_name=list(source_pin_names),
        scaffold_design_id=manifest["design_id"],
        scaffold_baseline_model=model,
        scaffold_node_origin=origins,
    )
    deg = torch.bincount(hybrid.edge_index.reshape(-1), minlength=hybrid.num_nodes)
    boundary_adapter_operation_total = int(
        repair_totals.get("many_to_one_boundary_merges", 0)
        + repair_totals.get("one_to_many_boundary_splits", 0)
        + repair_totals.get("dropped_incidence", 0)
    )
    report = {
        "model": model,
        "design_id": manifest["design_id"],
        "source_graph_path": str(manifest["source_graph_path"]),
        "source_num_nodes": int(source.num_nodes),
        "source_edge_count": int(source.edge_index.size(1)),
        "source_unique_edge_count": len(edge_set(source.edge_index)),
        "retained_scaffold_edge_role_metadata_available": bool(source_metadata_report.get("graph_match_ok")),
        "retained_scaffold_edge_pin_metadata_available": bool(source_metadata_report.get("graph_match_ok")),
        "retained_scaffold_metadata_reconstruction": source_metadata_report,
        "hybrid_num_nodes": int(hybrid.num_nodes),
        "hybrid_edge_count": int(hybrid.edge_index.size(1)),
        "hybrid_unique_edge_count": len(edge_set(hybrid.edge_index)),
        "node_count_delta_vs_source": int(hybrid.num_nodes) - int(source.num_nodes),
        "edge_count_delta_vs_source": int(hybrid.edge_index.size(1)) - int(source.edge_index.size(1)),
        "invalid_edge_endpoint": bool(((hybrid.edge_index < 0) | (hybrid.edge_index >= hybrid.num_nodes)).any().item()),
        "isolated_node_count": int((deg == 0).sum().item()),
        "candidate_count": len(candidates),
        "visible_information_contract": {
            "name": "v61_scaffold_reuse_tables_visible_information_v1",
            "uses_exact_cell_inventory": True,
            "uses_liberty_demand_count": True,
            "uses_all_liberty_output_sources": True,
            "uses_boundary_count_and_roles": True,
            "uses_exact_demand_pin_histogram": True,
            "uses_exact_output_pin_histogram": True,
            "uses_exact_source_budget_histogram": True,
            "uses_target_internal_source_to_demand_assignment": False,
            "selection": "table_aware_candidate_matching",
            "assembly": "deterministic_boundary_repair_with_explicit_repair_accounting",
            "boundary_mapping_policy": "minimum_cost_unique_incidence_assignment",
        },
        "selected_partition_count": len(reports),
        "repair_totals": dict(repair_totals),
        "repair_ops_total": boundary_adapter_operation_total,
        "repair_ops_per_partition": float(
            boundary_adapter_operation_total / max(len(reports), 1)
        ),
        "legacy_mixed_event_total": int(sum(repair_totals.values())),
        "repair_ops_definition": (
            "many_to_one_boundary_merges + one_to_many_boundary_splits + "
            "dropped_incidence; mismatch, capacity, collision, fallback, and "
            "component-violation counters are diagnostics"
        ),
        "extra_boundary_policy": str(extra_boundary_policy),
        "missing_boundary_policy": str(missing_boundary_policy),
        "partitions": reports,
    }
    return hybrid, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic repaired scaffold replacement for generic graph baselines.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--models", default="autograph,g2pt,digress")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--net-id", type=int, default=139)
    parser.add_argument("--boundary-stub-id", type=int, default=140)
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING))
    parser.add_argument("--visible-table-root", default=str(DEFAULT_VISIBLE_TABLE_ROOT))
    parser.add_argument(
        "--source-metadata-mode",
        choices=("none", "contract"),
        default="contract",
    )
    parser.add_argument(
        "--contract-cache-dir",
        default="/path/to/eda_synthesis_baselines/results/source_net_v61/full_design_stitch/scaffold_contract_cache",
    )
    parser.add_argument("--selection-manifest")
    parser.add_argument(
        "--extra-boundary-policy",
        choices=("drop", "merge_nearest", "merge_constrained"),
        default="drop",
        help="Diagnostic practical adapter for extra generated boundary nodes.",
    )
    parser.add_argument(
        "--missing-boundary-policy",
        choices=("leave", "one_to_many_adapter"),
        default="one_to_many_adapter",
        help="Adapter-layer handling for target boundaries absent from a candidate.",
    )
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    label_to_cell = load_label_to_cell(Path(args.mapping))
    pin_arities = load_pin_arities(label_to_cell)
    pin_names = load_pin_names(label_to_cell)
    visible_tables = load_visible_table_descriptors(Path(args.visible_table_root))
    out = Path(args.out_dir)
    rows = []
    for model in [item.strip() for item in args.models.split(",") if item.strip()]:
        forced_paths = None
        if args.selection_manifest:
            selection = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
            forced_paths = {
                int(row["partition_id"]): Path(row["path"])
                for row in selection["models"][model]["selected"]
            }
        model_out = out / model
        model_out.mkdir(parents=True, exist_ok=True)
        hybrid, report = replace_all_baseline(
            manifest,
            model,
            net_id=int(args.net_id),
            boundary_stub_id=int(args.boundary_stub_id),
            label_to_cell=label_to_cell,
            pin_arities=pin_arities,
            pin_names=pin_names,
            visible_tables=visible_tables,
            forced_paths=forced_paths,
            extra_boundary_policy=str(args.extra_boundary_policy),
            missing_boundary_policy=str(args.missing_boundary_policy),
            source_metadata_mode=str(args.source_metadata_mode),
            mapping_path=Path(args.mapping),
            contract_cache_dir=Path(args.contract_cache_dir),
        )
        graph_path = model_out / "hybrid_repaired_scaffold_all.pt"
        torch.save(hybrid, graph_path)
        report["hybrid_graph_path"] = str(graph_path)
        write_json(model_out / "baseline_repaired_scaffold_report.json", report)
        rows.append({
            "model": model,
            "candidate_count": report["candidate_count"],
            "hybrid_num_nodes": report["hybrid_num_nodes"],
            "hybrid_edge_count": report["hybrid_edge_count"],
            "node_delta": report["node_count_delta_vs_source"],
            "edge_delta": report["edge_count_delta_vs_source"],
            "repair_ops_total": report["repair_ops_total"],
            "repair_ops_per_partition": report["repair_ops_per_partition"],
            **{f"repair_{k}": v for k, v in report["repair_totals"].items()},
        })

    write_json(out / "baseline_repaired_scaffold_summary.json", {"rows": rows})
    lines = [
        "| Model | Candidates | Hybrid nodes | Hybrid edges | Node delta | Edge delta | Repair ops | Repair ops/partition | Dropped incidence | One-to-many boundary splits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['candidate_count']} | {row['hybrid_num_nodes']} | "
            f"{row['hybrid_edge_count']} | {row['node_delta']} | {row['edge_delta']} | "
            f"{row['repair_ops_total']} | {row['repair_ops_per_partition']:.2f} | "
            f"{row.get('repair_dropped_incidence', 0)} | {row.get('repair_one_to_many_boundary_splits', 0)} |"
        )
    (out / "baseline_repaired_scaffold_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "baseline_repaired_scaffold_summary.md")


if __name__ == "__main__":
    main()
