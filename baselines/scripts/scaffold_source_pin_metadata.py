#!/usr/bin/env python3
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

DATA_TOOLS = Path("/path/to/elda_data/tools")
if str(DATA_TOOLS) not in sys.path:
    sys.path.insert(0, str(DATA_TOOLS))

from circuit_kahypar.liberty import default_nangate45_liberty, parse_liberty_pin_specs  # noqa: E402
from circuit_kahypar.schema import load_cell_to_label_mapping  # noqa: E402
from enrich_netlist_contract_features import _load_or_build_contract  # noqa: E402


def resolve_mapped_netlist(source_graph_path: Path) -> Path:
    candidates = [source_graph_path.parent / "mapped_netlist.v"]
    if source_graph_path.parent.name == "30pt":
        candidates.append(
            source_graph_path.parent.parent
            / "30yosys"
            / f"{source_graph_path.stem}.v"
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "no mapped netlist for source graph; checked: "
        + ", ".join(str(path) for path in candidates)
    )


def restore_source_edge_metadata(
    source_graph: Any,
    *,
    design_id: str,
    source_graph_path: Path,
    mapping_path: Path,
    cache_dir: Path,
    yosys_path: Path = Path("/opt/OpenROAD/oss-cad-suite/bin/yosys"),
) -> tuple[torch.Tensor, torch.Tensor, list[str], dict[str, Any]]:
    """Recover source edge role/pin metadata only after an exact graph-contract match."""
    liberty = default_nangate45_liberty()
    mapped_netlist = resolve_mapped_netlist(source_graph_path)
    contract = _load_or_build_contract(
        design_id=str(design_id),
        mapped_netlist=mapped_netlist,
        source_graph_path=source_graph_path,
        mapping=load_cell_to_label_mapping(mapping_path),
        pin_specs=parse_liberty_pin_specs(liberty),
        liberty=liberty,
        yosys=yosys_path,
        cache_dir=cache_dir,
    )
    if not contract.get("graph_match_ok"):
        raise RuntimeError(
            "retained scaffold metadata recovery refused: "
            + str(contract.get("graph_match_reason", "unknown graph-contract mismatch"))
        )

    loads: dict[tuple[int, int], list[str]] = defaultdict(list)
    drivers: dict[tuple[int, int], list[str]] = defaultdict(list)
    for net_text, rows in contract.get("net_load_pins", {}).items():
        net = int(net_text)
        for row in rows:
            loads[(net, int(row["gate_node_id"]))].append(str(row["pin"]))
    for net_text, rows in contract.get("net_driver_pins", {}).items():
        net = int(net_text)
        for row in rows:
            drivers[(net, int(row["gate_node_id"]))].append(str(row["pin"]))

    all_pins = sorted({pin for rows in list(loads.values()) + list(drivers.values()) for pin in rows})
    pin_to_id = {pin: idx for idx, pin in enumerate(all_pins)}
    labels = [int(value) for value in source_graph.x.reshape(-1).tolist()]
    roles = []
    pins = []
    missing = ambiguous = inout = 0
    for src, dst in source_graph.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if labels[src] == -1 and labels[dst] != -1:
            net, gate = src, dst
        elif labels[dst] == -1 and labels[src] != -1:
            net, gate = dst, src
        else:
            roles.append(0)
            pins.append(-1)
            missing += 1
            continue
        load_pins = sorted(set(loads.get((net, gate), [])))
        driver_pins = sorted(set(drivers.get((net, gate), [])))
        if load_pins and driver_pins:
            inout += 1
            chosen_role, chosen_pin = 1, load_pins[0]
        elif load_pins:
            chosen_role, chosen_pin = 1, load_pins[0]
        elif driver_pins:
            chosen_role, chosen_pin = 2, driver_pins[0]
        else:
            roles.append(0)
            pins.append(-1)
            missing += 1
            continue
        ambiguous += int(len(load_pins) + len(driver_pins) > 1)
        roles.append(chosen_role)
        pins.append(pin_to_id[chosen_pin])

    report = {
        "method": "yosys_json_liberty_pin_direction_exact_graph_match_v1",
        "graph_match_ok": True,
        "graph_match_reason": contract.get("graph_match_reason"),
        "mapped_netlist": contract.get("mapped_netlist"),
        "edge_count": len(roles),
        "role_known_edge_count": sum(role in {1, 2} for role in roles),
        "pin_known_edge_count": sum(pin >= 0 for pin in pins),
        "missing_metadata_edge_count": int(missing),
        "ambiguous_collapsed_pin_edge_count": int(ambiguous),
        "inout_collapsed_edge_count": int(inout),
        "pin_vocabulary_size": len(all_pins),
    }
    return (
        torch.tensor(roles, dtype=torch.long),
        torch.tensor(pins, dtype=torch.long),
        all_pins,
        report,
    )
