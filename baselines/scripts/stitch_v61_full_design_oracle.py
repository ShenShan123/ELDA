#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_ROOT = Path("/path/to/ELDA")
for path in (BASE / "scripts", AUTOGRAPH_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    parse_liberty_pin_specs,
    run_yosys_flow,
)
from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict  # noqa: E402
from tools.v5_source_net_common import build_v5_tokenizer  # noqa: E402
from tools.validate_exported_netlist_structure import validate_verilog  # noqa: E402


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_clean_index(path: Path) -> dict[tuple[str, str, int], bool]:
    index: dict[tuple[str, str, int], bool] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            index[(row["split"], row["design_id"], int(row["partition_id"]))] = row.get("source_clean") == "True"
    return index


def design_partition_paths(manifest: Path, *, split: str, design_id: str) -> list[tuple[int, Path]]:
    out: list[tuple[int, Path]] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") != split:
                continue
            path = Path(row["path"])
            if not path.exists() or "__p" not in path.stem:
                continue
            design, part_text = path.stem.rsplit("__p", 1)
            if design != design_id:
                continue
            out.append((int(part_text), path))
    return sorted(out)


def tensor_value(value: Any, index: int) -> int:
    return int(value[index].item()) if torch.is_tensor(value) else int(value[index])


def stitch_partitions(
    items: list[tuple[int, Path]],
    *,
    net_id: int,
    boundary_stub_id: int,
    endpoint_key_mode: str,
) -> tuple[Data, dict]:
    labels: list[int] = []
    stitched_node_keys: list[str] = []
    edges: list[tuple[int, int]] = []
    roles: list[int] = []
    pin_ids: list[int] = []
    pin_to_id: dict[str, int] = {}
    node_by_key: dict[tuple, int] = {}
    endpoint_key_parts: dict[tuple, set[int]] = defaultdict(set)
    endpoint_key_roles: Counter = Counter()
    partition_summaries = []

    def pin_id_for(name: str) -> int:
        if name not in pin_to_id:
            pin_to_id[name] = len(pin_to_id)
        return pin_to_id[name]

    def node_for(key: tuple, label: int) -> int:
        if key not in node_by_key:
            node_by_key[key] = len(labels)
            labels.append(int(label))
            stitched_node_keys.append(json.dumps(list(key), sort_keys=True))
        return node_by_key[key]

    for part_id, path in items:
        graph = torch.load(path, map_location="cpu", weights_only=False)
        x = graph.x.reshape(-1).to(torch.long)
        pin_names = list(getattr(graph, "pin_id_to_name", []))
        edge_pin = getattr(graph, "edge_pin_id")
        edge_role = getattr(graph, "edge_role", getattr(graph, "edge_attr", None))
        endpoint_ns = getattr(graph, "edge_endpoint_namespace")
        endpoint_id = getattr(graph, "edge_endpoint_id")
        endpoint_type = getattr(graph, "edge_endpoint_type")
        private_output_net_indices = {int(v) for v in getattr(graph, "private_output_net_indices", [])}
        if edge_pin is None or edge_role is None or endpoint_ns is None or endpoint_id is None or endpoint_type is None:
            raise ValueError(f"partition lacks required endpoint metadata: {path}")

        local_to_global: dict[int, int] = {}
        gate_count = 0
        local_net_count = 0
        global_endpoint_count = 0
        for local_idx, label_tensor in enumerate(x.tolist()):
            label = int(label_tensor)
            if label in {int(net_id), int(boundary_stub_id)}:
                continue
            local_to_global[local_idx] = node_for(("cell", part_id, local_idx), label)
            gate_count += 1

        for eidx, (src, dst) in enumerate(graph.edge_index.t().tolist()):
            src = int(src)
            dst = int(dst)
            if src not in local_to_global:
                continue
            ns = tensor_value(endpoint_ns, eidx)
            eid = tensor_value(endpoint_id, eidx)
            etype = tensor_value(endpoint_type, eidx)
            role = tensor_value(edge_role, eidx)
            raw_pin_id = tensor_value(edge_pin, eidx)
            pin_name = pin_names[raw_pin_id] if 0 <= raw_pin_id < len(pin_names) else f"PIN_{raw_pin_id}"

            if (ns == 1 and etype == 1) or eid in private_output_net_indices:
                endpoint_key = ("local_net", part_id, eid)
                endpoint_label = int(net_id)
                local_net_count += endpoint_key not in node_by_key
            else:
                # Non-internal endpoints are cut/boundary identities. The endpoint id is
                # stable across partitions in the GC_FULL metadata for one source design.
                if endpoint_key_mode == "endpoint_id":
                    endpoint_key = ("global_endpoint", eid)
                elif endpoint_key_mode == "namespace_endpoint_type":
                    endpoint_key = ("global_endpoint", ns, eid, etype)
                elif endpoint_key_mode == "namespace_endpoint_role":
                    endpoint_key = ("global_endpoint", ns, eid, role)
                elif endpoint_key_mode == "namespace_endpoint_type_role":
                    endpoint_key = ("global_endpoint", ns, eid, etype, role)
                else:
                    raise ValueError(f"unknown endpoint key mode: {endpoint_key_mode}")
                endpoint_label = int(net_id)
                global_endpoint_count += endpoint_key not in node_by_key
                endpoint_key_parts[endpoint_key].add(part_id)
                endpoint_key_roles[(ns, etype, role)] += 1

            dst_global = node_for(endpoint_key, endpoint_label)
            edges.append((local_to_global[src], dst_global))
            roles.append(role)
            pin_ids.append(pin_id_for(str(pin_name)))

        partition_summaries.append({
            "partition_id": part_id,
            "path": str(path),
            "gate_count": gate_count,
            "local_net_count": local_net_count,
            "global_endpoint_touch_count": global_endpoint_count,
        })

    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edges else torch.empty((2, 0), dtype=torch.long)
    )
    graph = Data(
        x=torch.tensor(labels, dtype=torch.long).reshape(-1, 1),
        edge_index=edge_index,
        edge_role=torch.tensor(roles, dtype=torch.long),
        edge_attr=torch.tensor(roles, dtype=torch.long),
        edge_pin_id=torch.tensor(pin_ids, dtype=torch.long),
        pin_id_to_name=[pin for pin, _ in sorted(pin_to_id.items(), key=lambda kv: kv[1])],
        stitched_node_keys=stitched_node_keys,
        source_net_v61_schema_version="stitched_gc_full_oracle_v1",
    )
    report = {
        "partition_count": len(items),
        "node_count": len(labels),
        "edge_count": len(edges),
        "cell_count": sum(row["gate_count"] for row in partition_summaries),
        "local_net_count": sum(row["local_net_count"] for row in partition_summaries),
        "global_endpoint_count": sum(1 for key in node_by_key if key and key[0] == "global_endpoint"),
        "global_endpoint_multipart_count": sum(len(parts) > 1 for parts in endpoint_key_parts.values()),
        "global_endpoint_singlepart_count": sum(len(parts) == 1 for parts in endpoint_key_parts.values()),
        "endpoint_role_counter": {str(key): value for key, value in endpoint_key_roles.items()},
        "partitions": partition_summaries,
    }
    return graph, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch all clean partitions of one source design using GC_FULL endpoint metadata.")
    parser.add_argument("--design-id", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest", default="/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL/full_manifest.csv")
    parser.add_argument("--v5-root", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW")
    parser.add_argument("--source-clean-manifest", default="/path/to/eda_synthesis_baselines/results/source_net_v61/phase4g_source_clean_manifest/source_clean_manifest.csv")
    parser.add_argument("--run-yosys", action="store_true")
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    parser.add_argument(
        "--endpoint-key-mode",
        default="endpoint_id",
        choices=[
            "endpoint_id",
            "namespace_endpoint_type",
            "namespace_endpoint_role",
            "namespace_endpoint_type_role",
        ],
    )
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, _ = build_v5_tokenizer(Path(args.v5_root), max_length=12288)
    label_to_cell = dict(tokenizer.label_to_cell)
    clean_index = load_clean_index(Path(args.source_clean_manifest))
    items = [
        (part, path)
        for part, path in design_partition_paths(Path(args.manifest), split=args.split, design_id=args.design_id)
        if clean_index.get((args.split, args.design_id, part), False)
    ]
    if not items:
        raise ValueError(f"no clean partitions found for {args.split}/{args.design_id}")

    graph, report = stitch_partitions(
        items,
        net_id=int(tokenizer.net_id),
        boundary_stub_id=int(tokenizer.boundary_stub_id),
        endpoint_key_mode=args.endpoint_key_mode,
    )
    graph_path = out / "oracle_stitched_graph.pt"
    torch.save(graph, graph_path)

    liberty_path = default_nangate45_liberty()
    liberty = parse_liberty_pin_specs(liberty_path)
    records, drivers, loads, strict_summary, multidriver = build_strict_records(
        graph,
        net_id=int(tokenizer.net_id),
        boundary_stub_id=int(tokenizer.boundary_stub_id),
        label_to_cell=label_to_cell,
        liberty=liberty,
        multidriver_policy="error",
    )
    verilog_path = out / "oracle_stitched.verify_only.v"
    strict_pass = (
        strict_summary.get("strict_missing_required_input_pins", 0) == 0
        and strict_summary.get("strict_missing_min_output_count", 0) == 0
        and strict_summary.get("strict_multi_driver_net_count_after", 0) == 0
        and not multidriver
    )
    if strict_pass:
        emit_strict(
            records,
            drivers,
            loads,
            output_path=verilog_path,
            module_name=f"{args.design_id}_v61_oracle_stitched",
            liberty=liberty,
            multidriver_policy="error",
        )
        validation = validate_verilog(verilog_path)
    else:
        validation = {"skipped": True, "reason": "strict structural checks failed"}

    yosys = {"skipped": True}
    if args.run_yosys and strict_pass:
        yosys = run_yosys_flow(
            verilog_path,
            top=f"{args.design_id}_v61_oracle_stitched",
            liberty_path=liberty_path,
            yosys_bin=args.yosys_bin,
            log_path=out / "oracle_stitched_yosys.log",
        )

    report.update({
        "design_id": args.design_id,
        "split": args.split,
        "endpoint_key_mode": args.endpoint_key_mode,
        "graph_path": str(graph_path),
        "verilog_path": str(verilog_path) if verilog_path.exists() else "",
        "strict_pass": strict_pass,
        "strict_summary": strict_summary,
        "multidriver_net_count": len(multidriver),
        "validation": validation,
        "yosys": yosys,
    })
    write_json(out / "oracle_stitch_report.json", report)
    print(json.dumps({
        "design_id": args.design_id,
        "partition_count": report["partition_count"],
        "cell_count": report["cell_count"],
        "node_count": report["node_count"],
        "edge_count": report["edge_count"],
        "strict_pass": strict_pass,
        "multidriver_net_count": report["multidriver_net_count"],
        "yosys_check_pass": yosys.get("yosys_check_pass"),
        "out_dir": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
