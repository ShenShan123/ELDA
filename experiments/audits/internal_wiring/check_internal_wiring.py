#!/usr/bin/env python3
"""Read-only check (2026-11-13): are the internal connections of every generated candidate preserved in the
final Verilog of the 100-design flow (paper Section III-E / V-E)?

Internal connection = an edge of the assembled (hybrid) graph whose cell node and net node both come from the same
generated partition (scaffold_node_origin 'generated_p<k>:...'). Boundary nets merged into the scaffold carry scaffold
origins and are not internal. For each internal edge we check, in the Verilog that entered OpenROAD
(openroad/v61/assembled.port_fixed.v), that instance u_<cell> connects the edge's pin to net n_<net>.
Usage: check_internal_wiring.py <python with torch_geometric> -> results.json, printed summary"""
import collections, json, re, sys
from pathlib import Path
import torch

ROOT = Path("/path/to/ELDA/paper/results/source_net_v61/full_design_stitch/random100_medium_n1900_3500_strict_20260724/designs")
OUT = Path(__file__).resolve().parent
INST = re.compile(r"^\s*(\w+)\s+u_(\d+)\s*\((.*)\);\s*$")
PIN = re.compile(r"\.(\w+)\(([^()]*)\)")


def parse_verilog(path):
    inst = {}
    for line in path.read_text().splitlines():
        m = INST.match(line)
        if m:
            inst[int(m.group(2))] = {p: n.strip() for p, n in PIN.findall(m.group(3))}
    return inst


def part(origin):
    m = re.match(r"generated_p(\d+):", str(origin))
    return int(m.group(1)) if m else None


def check(design_dir):
    g = torch.load(design_dir / "common_k1024/v61/hybrid_generated_replace_all.pt", weights_only=False)
    inst = parse_verilog(design_dir / "openroad/v61/assembled.port_fixed.v")
    origin = g.scaffold_node_origin
    pins = g.pin_id_to_name
    src, dst = g.edge_index.tolist()
    stats = collections.Counter()
    bad = []
    for s, d, pid, role in zip(src, dst, g.edge_pin_id.tolist(), g.edge_role.tolist()):
        cell, net = (s, d) if s in inst else (d, s)
        if cell not in inst:
            stats["edge_without_instance"] += 1
            continue
        ps, pn = part(origin[cell]), part(origin[net])
        internal = ps is not None and ps == pn
        kind = "internal" if internal else "boundary_or_scaffold"
        pin = pins[pid] if 0 <= pid < len(pins) else None
        got = inst[cell].get(pin)
        ok = got == f"n_{net}"
        stats[f"{kind}_total"] += 1
        stats[f"{kind}_{'kept' if ok else 'changed'}"] += 1
        if internal and not ok:
            bad.append(dict(cell=cell, net=net, pin=pin, role=role, now=got))
    return dict(stats), bad


def main():
    designs = sorted(p for p in ROOT.iterdir() if (p / "openroad/v61/assembled.port_fixed.v").is_file())
    res, total = {}, collections.Counter()
    for d in designs:
        stats, bad = check(d)
        res[d.name] = dict(stats=stats, changed_internal=bad)
        total.update(stats)
    (OUT / "results.json").write_text(json.dumps(dict(designs=len(designs), totals=total, per_design=res), indent=1))
    print("designs", len(designs))
    for k, v in sorted(total.items()):
        print(f"  {k:36s} {v}")
    print("designs with any changed internal connection:", sum(bool(r["changed_internal"]) for r in res.values()))


if __name__ == "__main__":
    main()
