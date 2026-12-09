"""Explicit module-output bindings b_out: P_out -> S for exported netlists.

A module output observes an existing source net; it is not a cell-input demand.
Binding an output therefore adds a port declaration and ``assign port = net``
only: no cell, driver, or cell-input assignment is added or inferred, and
source budgets (internal cell-input demand counts) are unchanged.

The default exporters expose terminal sources (driven nets without internal
loads) as outputs. An explicit binding map additionally exposes shared source
nets, aliases, primary-input passthrough, and constants.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping

CONSTANT_NETS = {"1'b0", "1'b1"}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def validate_output_bindings(bindings: Mapping[str, str], *, declared: Iterable[str], nets: Iterable[str]) -> None:
    """Reject new port names that clash with declarations and bindings to absent nets."""
    declared = set(declared)
    nets = set(nets)
    for port, net in bindings.items():
        if not _IDENTIFIER.fullmatch(str(port)) or port in declared:
            raise ValueError(f"Invalid or already declared output name: {port}")
        if net not in nets and net not in CONSTANT_NETS:
            raise ValueError(f"Binding references an absent source net: {net}")


def output_binding_lines(bindings: Mapping[str, str]) -> List[str]:
    lines = []
    for port, net in bindings.items():
        lines.extend([f"  output {port};", f"  assign {port} = {net};"])
    return lines


def bind_outputs_in_verilog(text: str, bindings: Mapping[str, str]) -> tuple[str, Dict]:
    """Add explicit output bindings to the last module of structural Verilog text."""
    matches = list(re.finditer(r"\bmodule\s+(\w+)\s*\(([^;]*)\);(.*?)\bendmodule\b", text, re.S))
    if not matches:
        raise ValueError("No structural module")
    match = matches[-1]
    top, ports_text, body = match[1], match[2], match[3]
    ports = [s.strip() for s in ports_text.split(",") if s.strip()]
    nets = set(re.findall(r"\b(?:input|output|wire)\s+(\w+)\s*;", body))
    validate_output_bindings(bindings, declared=nets | set(ports), nets=nets)
    ports.extend(bindings)
    replacement = f"module {top}({', '.join(ports)});\n{body}\n" + "\n".join(output_binding_lines(bindings)) + "\nendmodule"
    info = {"top": top, "output_bindings": dict(bindings), "added_cells": 0, "inferred_connections": 0}
    return text[:match.start()] + replacement + text[match.end():], info


def bindings_from_sources(payload: Mapping, po_bindings: Mapping[str, str]) -> Dict[str, str]:
    """Map {port: source_id} to strict-exporter net names via decode_source_net node order."""
    ncell = len(payload["cells"])
    sources = {s["source_id"]: (i, s) for i, s in enumerate(payload["sources"])}
    out = {}
    for port, sid in po_bindings.items():
        if sid not in sources:
            raise ValueError(f"Unknown source ID in output binding: {sid}")
        ordinal, source = sources[sid]
        if source["source_kind"] == "CONSTANT_SOURCE":
            constants = {"__CONST0__": "1'b0", "__CONST1__": "1'b1"}
            if source["source_pin"] not in constants:
                raise ValueError("Unrecognized explicit constant source")
            out[port] = constants[source["source_pin"]]
        else:
            out[port] = f"n_{ncell + ordinal}"
    return out
