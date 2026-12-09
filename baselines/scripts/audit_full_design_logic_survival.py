#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
CASE = ROOT / "results/source_net_v61/full_design_stitch/verilog_ethernet_udp_ip_rx_64__area1/post_metric_selected_comparison"
BACKEND = ROOT / "reports/final_baseline/phase10_7_full_design_case_study/openroad_nangate45"
ORFS = Path("/path/to/openroad/OpenROAD-flow-scripts/flow/results/nangate45")
LIBERTY = Path(
    "/path/to/openroad/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/"
    "NangateOpenCellLibrary_typical.lib"
)
YOSYS = Path("/opt/OpenROAD/oss-cad-suite/bin/yosys")
ORIGINAL_NETLIST = Path(
    "/path/to/elda_data/external_benchmarks_nangate45_expand_area/"
    "verilog_ethernet_udp_ip_rx_64__area1/mapped_netlist.v"
)
ORIGINAL_TOP = "udp_ip_rx_64"
CONTRACT = ROOT / (
    "results/source_net_v61/full_design_stitch/scaffold_contract_cache/"
    "verilog_ethernet_udp_ip_rx_64__area1.netlist_contract.json"
)

METHODS = {
    "PANDA": {
        "slug": "v61",
        "graph": CASE / "v61/hybrid_generated_replace_all.pt",
        "pre": BACKEND / "v61/assembled.backend.v",
        "post": ORFS / "assembled_v61/base/1_synth.v",
        "top": "assembled_v61",
    },
    "AutoGraph-labeled": {
        "slug": "autograph",
        "graph": CASE / "baselines/autograph/hybrid_repaired_scaffold_all.pt",
        "pre": BACKEND / "autograph/assembled.backend.v",
        "post": ORFS / "assembled_autograph/base/1_synth.v",
        "top": "assembled_autograph",
    },
    "G2PT-labeled": {
        "slug": "g2pt",
        "graph": CASE / "baselines/g2pt/hybrid_repaired_scaffold_all.pt",
        "pre": BACKEND / "g2pt/assembled.backend.v",
        "post": ORFS / "assembled_g2pt/base/1_synth.v",
        "top": "assembled_g2pt",
    },
    "DiGress": {
        "slug": "digress",
        "graph": CASE / "baselines/digress/hybrid_repaired_scaffold_all.pt",
        "pre": BACKEND / "digress/assembled.backend.v",
        "post": ORFS / "assembled_digress/base/1_synth.v",
        "top": "assembled_digress",
    },
}

SEQUENTIAL_RE = re.compile(r"^(?:S?DFF|DFF|DLH|DLL|TLAT|LATCH)")
CONSTANT_RE = re.compile(r"^(?:TIEHI|TIELO|LOGIC0|LOGIC1)")
INSTANCE_RE = re.compile(r"^u_(\d+)$")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def yosys_json(verilog: Path, top: str, output: Path) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = (
        f"read_liberty -lib {LIBERTY}; read_verilog {verilog}; "
        f"hierarchy -top {top}; write_json {output}"
    )
    subprocess.run(
        [str(YOSYS), "-q", "-p", command],
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    return payload["modules"][top]


def yosys_no_keep_opt_clean_json(verilog: Path, top: str, output: Path) -> dict[str, Any]:
    sanitized = output.with_suffix(".no_keep.v")
    sanitized.parent.mkdir(parents=True, exist_ok=True)
    sanitized.write_text(
        verilog.read_text(encoding="utf-8").replace("(* keep *) ", ""),
        encoding="utf-8",
    )
    command = (
        f"read_liberty -lib {LIBERTY}; read_verilog {sanitized}; "
        f"hierarchy -top {top}; opt_clean -purge; write_json {output}"
    )
    subprocess.run(
        [str(YOSYS), "-q", "-p", command],
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    return payload["modules"][top]


def yosys_no_keep_full_remap_json(verilog: Path, top: str, output: Path) -> dict[str, Any]:
    sanitized = output.with_suffix(".no_keep.v")
    sanitized.parent.mkdir(parents=True, exist_ok=True)
    sanitized.write_text(
        verilog.read_text(encoding="utf-8").replace("(* keep *) ", ""),
        encoding="utf-8",
    )
    command = (
        f"read_liberty -ignore_miss_func {LIBERTY}; read_verilog {sanitized}; "
        f"hierarchy -top {top}; flatten; proc; opt; techmap; opt; "
        f"dfflibmap -liberty {LIBERTY}; abc -liberty {LIBERTY}; "
        f"clean -purge; write_json {output}"
    )
    subprocess.run(
        [str(YOSYS), "-q", "-p", command],
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    return payload["modules"][top]


def natural_port_node_ids(out: Path) -> tuple[set[int], set[int]]:
    module = yosys_json(ORIGINAL_NETLIST, ORIGINAL_TOP, out / "yosys_json/original.json")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    bit_to_node = {int(bit): int(node) for node, bit in contract["net_bits"].items()}
    inputs: set[int] = set()
    outputs: set[int] = set()
    for port in module.get("ports", {}).values():
        nodes = {
            bit_to_node[int(bit)]
            for bit in port.get("bits", [])
            if isinstance(bit, int) and int(bit) in bit_to_node
        }
        if port.get("direction") in {"input", "inout"}:
            inputs.update(nodes)
        if port.get("direction") in {"output", "inout"}:
            outputs.update(nodes)
    return inputs, outputs


def origin_partition(origin: str) -> str | None:
    if origin.startswith("source_keep:"):
        return None
    return origin.split(":", 1)[0]


def generated_instances(graph: Any, module: dict[str, Any]) -> tuple[set[str], dict[str, str]]:
    origins = [str(item) for item in graph.scaffold_node_origin]
    generated: set[str] = set()
    partitions: dict[str, str] = {}
    for name in module.get("cells", {}):
        match = INSTANCE_RE.match(name)
        if not match:
            continue
        node_id = int(match.group(1))
        if node_id >= len(origins):
            continue
        partition = origin_partition(origins[node_id])
        if partition is not None:
            generated.add(name)
            partitions[name] = partition
    return generated, partitions


def generated_net_names(graph: Any, module: dict[str, Any]) -> set[str]:
    origins = [str(item) for item in graph.scaffold_node_origin]
    result = set()
    for name in module.get("netnames", {}):
        match = re.fullmatch(r"n_(\d+)", name)
        if match and int(match.group(1)) < len(origins):
            if origin_partition(origins[int(match.group(1))]) is not None:
                result.add(name)
    return result


def build_flow(module: dict[str, Any]) -> dict[str, Any]:
    cells = module.get("cells", {})
    bit_drivers: dict[Any, set[str]] = defaultdict(set)
    bit_loads: dict[Any, set[str]] = defaultdict(set)
    cell_inputs: dict[str, set[Any]] = defaultdict(set)
    cell_outputs: dict[str, set[Any]] = defaultdict(set)
    sequential = set()
    constants = set()

    for name, cell in cells.items():
        cell_type = str(cell.get("type", "")).lstrip("\\")
        if SEQUENTIAL_RE.match(cell_type):
            sequential.add(name)
        if CONSTANT_RE.match(cell_type):
            constants.add(name)
        directions = cell.get("port_directions", {})
        for port, bits in cell.get("connections", {}).items():
            direction = directions.get(port)
            for bit in bits:
                if direction == "output":
                    bit_drivers[bit].add(name)
                    cell_outputs[name].add(bit)
                elif direction in {"input", "inout"}:
                    bit_loads[bit].add(name)
                    cell_inputs[name].add(bit)

    input_bits = {
        bit
        for port in module.get("ports", {}).values()
        if port.get("direction") in {"input", "inout"}
        for bit in port.get("bits", [])
    }
    output_bits = {
        bit
        for port in module.get("ports", {}).values()
        if port.get("direction") in {"output", "inout"}
        for bit in port.get("bits", [])
    }

    cell_successors: dict[str, set[str]] = defaultdict(set)
    cell_predecessors: dict[str, set[str]] = defaultdict(set)
    for bit, drivers in bit_drivers.items():
        for driver in drivers:
            for load in bit_loads.get(bit, set()):
                cell_successors[driver].add(load)
                cell_predecessors[load].add(driver)

    return {
        "cells": cells,
        "cell_inputs": cell_inputs,
        "cell_outputs": cell_outputs,
        "bit_drivers": bit_drivers,
        "bit_loads": bit_loads,
        "input_bits": input_bits,
        "output_bits": output_bits,
        "successors": cell_successors,
        "predecessors": cell_predecessors,
        "sequential": sequential,
        "constants": constants,
    }


def closure(starts: set[str], adjacency: dict[str, set[str]]) -> set[str]:
    seen = set(starts)
    queue = deque(starts)
    while queue:
        node = queue.popleft()
        for nxt in adjacency.get(node, set()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def output_cone(flow: dict[str, Any]) -> tuple[set[str], int, int]:
    sink_drivers = {
        cell
        for bit in flow["output_bits"]
        for cell in flow["bit_drivers"].get(bit, set())
    }
    cone = closure(sink_drivers, flow["predecessors"])
    dependent_outputs = sum(
        bool(flow["bit_drivers"].get(bit, set()) & cone) for bit in flow["output_bits"]
    )
    return cone, dependent_outputs, len(flow["output_bits"])


def pi_reachable(flow: dict[str, Any]) -> set[str]:
    starts = {
        cell
        for bit in flow["input_bits"]
        for cell in flow["bit_loads"].get(bit, set())
    }
    return closure(starts, flow["successors"])


def constant_only_cells(flow: dict[str, Any]) -> set[str]:
    constant_bits: set[Any] = {"0", "1", "x", "z"}
    for cell in flow["constants"]:
        constant_bits.update(flow["cell_outputs"].get(cell, set()))
    constant_cells = set(flow["constants"])
    changed = True
    while changed:
        changed = False
        for name in flow["cells"]:
            if name in constant_cells or name in flow["sequential"]:
                continue
            inputs = flow["cell_inputs"].get(name, set())
            if inputs and all(
                bit in constant_bits
                or bool(flow["bit_drivers"].get(bit, set()) & constant_cells)
                for bit in inputs
            ):
                constant_cells.add(name)
                constant_bits.update(flow["cell_outputs"].get(name, set()))
                changed = True
    return constant_cells


def analyze(
    name: str,
    cfg: dict[str, Any],
    out: Path,
    natural_inputs: set[int],
    natural_outputs: set[int],
) -> dict[str, Any]:
    graph = torch.load(cfg["graph"], map_location="cpu", weights_only=False)
    pre = yosys_json(cfg["pre"], cfg["top"], out / "yosys_json" / f"{cfg['slug']}.pre.json")
    post = yosys_json(cfg["post"], cfg["top"], out / "yosys_json" / f"{cfg['slug']}.post.json")
    no_keep = yosys_no_keep_opt_clean_json(
        cfg["pre"], cfg["top"], out / "yosys_json" / f"{cfg['slug']}.no_keep_opt_clean.json"
    )
    full_remap = yosys_no_keep_full_remap_json(
        cfg["pre"], cfg["top"], out / "yosys_json" / f"{cfg['slug']}.no_keep_full_remap.json"
    )
    generated_pre, partitions = generated_instances(graph, pre)
    generated_post, _ = generated_instances(graph, post)
    retained = generated_pre & generated_post
    generated_no_keep, _ = generated_instances(graph, no_keep)
    full_remap_cells = {
        cell_name
        for cell_name, cell in full_remap.get("cells", {}).items()
        if str(cell.get("type", "")) != "$scopeinfo"
    }
    pre_nets = generated_net_names(graph, pre)
    post_nets = generated_net_names(graph, post)
    retained_nets = pre_nets & post_nets
    flow = build_flow(post)
    cone, dependent_outputs, output_count = output_cone(flow)
    pi_cells = pi_reachable(flow)
    effective = pi_cells & cone
    constant_only = constant_only_cells(flow)

    partition_names = sorted(set(partitions.values()))
    path_partitions = {
        partitions[cell] for cell in retained & effective if cell in partitions
    }
    nonzero_depth_partitions = set()
    for cell in retained:
        partition = partitions.get(cell)
        if partition is None or cell in flow["sequential"]:
            continue
        if any(
            pred in retained
            and partitions.get(pred) == partition
            and pred not in flow["sequential"]
            for pred in flow["predecessors"].get(cell, set())
        ):
            nonzero_depth_partitions.add(partition)

    generated_seq = generated_pre & flow["sequential"]
    observable_seq = generated_seq & cone
    generated_in_output_cone = retained & cone
    retained_source_ids = {
        int(str(origin).split(":", 1)[1])
        for origin in graph.scaffold_node_origin
        if str(origin).startswith("source_keep:")
    }
    natural_inputs_preserved = natural_inputs & retained_source_ids
    natural_outputs_preserved = natural_outputs & retained_source_ids
    natural_observability_available = bool(natural_outputs) and (
        len(natural_outputs_preserved) == len(natural_outputs)
    )
    row = {
        "method": name,
        "generated_cells_inserted": len(generated_pre),
        "generated_cells_retained_exact_name": len(retained),
        "cell_survival_rate": len(retained) / max(len(generated_pre), 1),
        "no_keep_opt_clean_cell_survival_rate": len(generated_pre & generated_no_keep)
        / max(len(generated_pre), 1),
        "no_keep_dead_logic_deletion_rate": 1.0
        - len(generated_pre & generated_no_keep) / max(len(generated_pre), 1),
        "full_remap_exact_instance_survival_rate": len(generated_pre & full_remap_cells)
        / max(len(generated_pre), 1),
        "post_synthesis_generated_logic_equivalent_cell_count": len(full_remap_cells),
        "post_synthesis_equivalent_cell_count_ratio": len(full_remap_cells)
        / max(len(generated_pre), 1),
        "constant_propagation_deletion_rate_observed": 0.0 if not (generated_pre - retained) else None,
        "generated_nets_inserted": len(pre_nets),
        "generated_nets_retained_exact_name": len(retained_nets),
        "generated_net_survival_rate": len(retained_nets) / max(len(pre_nets), 1),
        "generated_cells_in_observable_output_cone": len(generated_in_output_cone),
        "generated_cell_observable_cone_ratio": (
            len(generated_in_output_cone) / max(len(generated_pre), 1)
            if natural_observability_available
            else None
        ),
        "declared_output_bit_dependency_ratio": (
            dependent_outputs / max(output_count, 1) if natural_observability_available else None
        ),
        "inferred_port_generated_cell_observable_cone_ratio_diagnostic": len(generated_in_output_cone)
        / max(len(generated_pre), 1),
        "inferred_port_output_dependency_ratio_diagnostic": dependent_outputs / max(output_count, 1),
        "declared_output_bit_count": output_count,
        "partition_count": len(partition_names),
        "partitions_with_pi_to_output_path": len(path_partitions),
        "partition_pi_to_output_path_rate": (
            len(path_partitions) / max(len(partition_names), 1)
            if natural_observability_available
            else None
        ),
        "inferred_port_partition_pi_to_output_path_rate_diagnostic": len(path_partitions)
        / max(len(partition_names), 1),
        "partitions_with_nonzero_internal_combinational_depth": len(nonzero_depth_partitions),
        "combinational_depth_nonzero_rate": len(nonzero_depth_partitions) / max(len(partition_names), 1),
        "constant_driven_generated_cell_count": len(generated_pre & constant_only),
        "constant_driven_cone_ratio": len(generated_pre & constant_only) / max(len(generated_pre), 1),
        "generated_sequential_cell_count": len(generated_seq),
        "observable_generated_sequential_cell_count": len(observable_seq),
        "sequential_state_observable_rate": (
            len(observable_seq) / len(generated_seq)
            if generated_seq and natural_observability_available
            else None
        ),
        "inferred_port_sequential_state_observable_rate_diagnostic": (
            len(observable_seq) / len(generated_seq) if generated_seq else None
        ),
        "natural_input_node_count": len(natural_inputs),
        "natural_input_node_preserved_count": len(natural_inputs_preserved),
        "natural_output_node_count": len(natural_outputs),
        "natural_output_node_preserved_count": len(natural_outputs_preserved),
        "natural_observability_available": natural_observability_available,
        "lineage_definition": "exact u_<hybrid-node-id> instance-name retention from backend input to ORFS 1_synth.v",
        "important_caveat": (
            "The current hybrid preserves zero natural output nodes. Natural-output observability is N/A. "
            "Exact-name retention and full-remap equivalent cell count are separate metrics."
        ),
        "paths": {key: str(cfg[key]) for key in ("graph", "pre", "post")},
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "reports/final_baseline/phase10_7_full_design_case_study/nondegeneracy_logic_survival",
    )
    args = parser.parse_args()
    natural_inputs, natural_outputs = natural_port_node_ids(args.out_dir)
    rows = [
        analyze(name, cfg, args.out_dir, natural_inputs, natural_outputs)
        for name, cfg in METHODS.items()
    ]
    write_json(args.out_dir / "logic_survival_summary.json", {"rows": rows})

    columns = [
        ("Method", "method"),
        ("Inserted gen. cells", "generated_cells_inserted"),
        ("Cell survival ↑", "cell_survival_rate"),
        ("No-keep exact-name opt-clean retention ↑", "no_keep_opt_clean_cell_survival_rate"),
        ("Dead-logic deletion ↓", "no_keep_dead_logic_deletion_rate"),
        ("Post-synth equiv. cells", "post_synthesis_generated_logic_equivalent_cell_count"),
        ("Post-synth equiv. cell ratio", "post_synthesis_equivalent_cell_count_ratio"),
        ("Const.-prop. deletion ↓", "constant_propagation_deletion_rate_observed"),
        ("Gen.-net survival ↑", "generated_net_survival_rate"),
        ("Effective output dependency ↑", "declared_output_bit_dependency_ratio"),
        ("Observable gen.-cell ratio ↑", "generated_cell_observable_cone_ratio"),
        ("PI→output partition rate ↑", "partition_pi_to_output_path_rate"),
        ("Nonzero comb. depth ↑", "combinational_depth_nonzero_rate"),
        ("Constant-driven cone ↓", "constant_driven_cone_ratio"),
        ("Observable sequential state ↑", "sequential_state_observable_rate"),
    ]
    lines = [
        "# Full-design generated-logic survival audit",
        "",
        "| " + " | ".join(label for label, _ in columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for row in rows:
        values = []
        for _, key in columns:
            value = row[key]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            elif value is None:
                values.append("N/A")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "Cell/net survival uses exact `u_<hybrid-node-id>` / `n_<hybrid-node-id>` lineage from the backend input to ORFS `1_synth.v`.",
        "The current backend audit netlists place `(* keep *)` on nets and expose inferred graph-terminal ports. Therefore survival is evidence that generated logic reaches routed implementation, but is not an unprotected optimization-robustness result.",
        "Natural-output observability is reported as N/A: the source has 417 natural output nodes, while the current four hybrids preserve 0. Inferred-port diagnostics remain only in JSON and are not publication metrics.",
    ]
    (args.out_dir / "logic_survival_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (args.out_dir / "logic_survival_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key for _, key in columns])
        writer.writeheader()
        writer.writerows({key: row[key] for _, key in columns} for row in rows)
    print(args.out_dir / "logic_survival_table.md")


if __name__ == "__main__":
    main()
