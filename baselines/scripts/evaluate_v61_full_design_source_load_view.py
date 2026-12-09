#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from scipy.stats import wasserstein_distance


ROOT = Path("/path/to/eda_synthesis_baselines")
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scaffold_source_pin_metadata import restore_source_edge_metadata  # noqa: E402


FANOUT_BINS = (
    ("0", 0, 0),
    ("1", 1, 1),
    ("2_4", 2, 4),
    ("5_8", 5, 8),
    ("9_16", 9, 16),
    ("17_PLUS", 17, None),
)


def fanout_bin(value: int) -> str:
    for name, lower, upper in FANOUT_BINS:
        if value >= lower and (upper is None or value <= upper):
            return name
    raise AssertionError(value)


def tv(left: Counter, right: Counter) -> float:
    left_total = float(sum(left.values()) or 1)
    right_total = float(sum(right.values()) or 1)
    return 0.5 * sum(
        abs(float(left.get(key, 0)) / left_total - float(right.get(key, 0)) / right_total)
        for key in set(left) | set(right)
    )


def source_kind(driver_count: int, load_count: int) -> str:
    if driver_count > 1:
        return "MULTI_DRIVER"
    if driver_count == 1:
        return "CELL_OUTPUT" if load_count else "CELL_OUTPUT_ZERO_LOAD"
    if load_count:
        return "BOUNDARY_SOURCE"
    return "UNUSED_SOURCE"


def extract(
    graph: Any,
    *,
    edge_role: torch.Tensor,
    edge_pin_id: torch.Tensor,
) -> dict[str, Any]:
    labels = [int(value) for value in graph.x.reshape(-1).tolist()]
    roles = edge_role.reshape(-1).to(torch.long).tolist()
    pins = edge_pin_id.reshape(-1).to(torch.long).tolist()
    if len(roles) != int(graph.edge_index.size(1)) or len(pins) != len(roles):
        raise ValueError("edge role/pin metadata does not align with edge_index")
    net_nodes = {idx for idx, label in enumerate(labels) if label in {-1, 139, 140}}
    drivers: dict[int, set[tuple[int, int]]] = defaultdict(set)
    loads: dict[int, set[tuple[int, int]]] = defaultdict(set)
    unknown: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for edge_id, (src, dst) in enumerate(graph.edge_index.t().tolist()):
        src, dst = int(src), int(dst)
        if (src in net_nodes) == (dst in net_nodes):
            continue
        net = src if src in net_nodes else dst
        cell = dst if src in net_nodes else src
        endpoint = (cell, int(pins[edge_id]))
        role = int(roles[edge_id])
        if role == 1:
            loads[net].add(endpoint)
        elif role == 2:
            drivers[net].add(endpoint)
        else:
            unknown[net].add(endpoint)
    joint = Counter()
    kind_hist = Counter()
    pin_hist = Counter()
    fanouts = []
    multi_driver = 0
    zero_load = 0
    active_sources = 0
    for net in sorted(net_nodes):
        driver_count = len(drivers[net])
        load_count = len(loads[net])
        kind = source_kind(driver_count, load_count)
        if driver_count or load_count or unknown[net]:
            active_sources += 1
        multi_driver += int(driver_count > 1)
        zero_load += int(driver_count > 0 and load_count == 0)
        kind_hist[kind] += 1
        joint[(kind, fanout_bin(load_count))] += 1
        fanouts.append(load_count)
        pin_hist.update(pin for _cell, pin in loads[net])
    known_load_count = sum(len(value) for value in loads.values())
    unknown_endpoint_count = sum(len(value) for value in unknown.values())
    return {
        "net_node_count": len(net_nodes),
        "active_source_count": active_sources,
        "load_demand_count": known_load_count,
        "unknown_role_endpoint_count": unknown_endpoint_count,
        "load_pin_identity_coverage": sum(count for pin, count in pin_hist.items() if pin >= 0)
        / max(known_load_count, 1),
        "multi_driver_source_count": multi_driver,
        "zero_load_cell_output_count": zero_load,
        "source_kind_hist": kind_hist,
        "source_kind_fanout_joint_hist": joint,
        "load_pin_hist": pin_hist,
        "fanout_values": fanouts,
    }


def serializable(features: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in features.items():
        if isinstance(value, Counter):
            out[key] = {str(item): int(count) for item, count in value.items()}
        else:
            out[key] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare full designs in a V6.1-compatible source-load view.")
    parser.add_argument("--design", required=True)
    parser.add_argument("--source-graph", required=True)
    parser.add_argument("--generated", action="append", required=True, help="NAME=GRAPH_PT")
    parser.add_argument("--out-json", required=True)
    parser.add_argument(
        "--mapping",
        default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt",
    )
    parser.add_argument(
        "--contract-cache-dir",
        default=str(ROOT / "results/source_net_v61/full_design_stitch/scaffold_contract_cache"),
    )
    args = parser.parse_args()

    source = torch.load(args.source_graph, map_location="cpu", weights_only=False)
    source_roles, source_pins, _pin_names, metadata = restore_source_edge_metadata(
        source,
        design_id=args.design,
        source_graph_path=Path(args.source_graph),
        mapping_path=Path(args.mapping),
        cache_dir=Path(args.contract_cache_dir),
    )
    if not metadata.get("graph_match_ok"):
        raise RuntimeError(f"source role/pin reconstruction failed: {metadata}")
    reference = extract(source, edge_role=source_roles, edge_pin_id=source_pins)
    rows = []
    for item in args.generated:
        name, path_text = item.split("=", 1)
        path = Path(path_text)
        graph = torch.load(path, map_location="cpu", weights_only=False)
        generated = extract(
            graph,
            edge_role=graph.edge_role,
            edge_pin_id=graph.edge_pin_id,
        )
        rows.append(
            {
                "name": name,
                "path": str(path),
                "metrics": {
                    "source_kind_fanout_TV": tv(
                        generated["source_kind_fanout_joint_hist"],
                        reference["source_kind_fanout_joint_hist"],
                    ),
                    "source_kind_TV": tv(generated["source_kind_hist"], reference["source_kind_hist"]),
                    "load_pin_TV": tv(generated["load_pin_hist"], reference["load_pin_hist"]),
                    "fanout_W1": float(
                        wasserstein_distance(generated["fanout_values"], reference["fanout_values"])
                    ),
                    "source_count_relative_error": abs(
                        generated["net_node_count"] - reference["net_node_count"]
                    ) / max(reference["net_node_count"], 1),
                    "load_demand_count_relative_error": abs(
                        generated["load_demand_count"] - reference["load_demand_count"]
                    ) / max(reference["load_demand_count"], 1),
                },
                "generated": serializable(generated),
            }
        )
    payload = {
        "design": args.design,
        "definition": "V6.1-compatible full-design source kind -> unique load pin endpoint view",
        "source_metadata": metadata,
        "reference": serializable(reference),
        "rows": rows,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
