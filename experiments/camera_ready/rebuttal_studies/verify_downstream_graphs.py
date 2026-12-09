"""Check ML feature connectivity against independently flattened Yosys netlists."""
from collections import Counter, defaultdict, deque
from pathlib import Path
import argparse
import json
import subprocess

from audit_frozen import HERE, write
from build_downstream import graph_signature, load_jsonl, load_specs
from stitch_sta_pilot import LIBERTY


def verify(row, folder, specs):
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "flattened.json"
    script = folder / "check.ys"
    script.write_text(f"read_liberty -lib {LIBERTY}\nread_verilog {row['netlist']}\nhierarchy -check -top rebuttal_stitch\nflatten\ncheck\nwrite_json {destination}\n")
    run = subprocess.run(["/opt/OpenROAD/oss-cad-suite/bin/yosys", "-s", str(script)], capture_output=True, text=True, timeout=30)
    (folder / "yosys.log").write_text(run.stdout + run.stderr)
    assert run.returncode == 0, run.stdout + run.stderr
    top = json.loads(destination.read_text())["modules"]["rebuttal_stitch"]
    assert {c["type"] for c in top["cells"].values()} - set(specs) <= {"$scopeinfo"}
    cells = [c for c in top["cells"].values() if c["type"] in specs]
    pi = {bit for p in top["ports"].values() if p["direction"] == "input" for bit in p["bits"]}
    po = [bit for p in top["ports"].values() if p["direction"] == "output" for bit in p["bits"]]
    drivers = {}
    features = [[0.] * 8 for _ in cells]
    types = [c["type"] for c in cells]
    for i, cell in enumerate(cells):
        features[i][0] = len(specs[cell["type"]]["inputs"])
        features[i][1] = len(specs[cell["type"]]["outputs"])
        for pin in specs[cell["type"]]["outputs"]:
            for bit in cell["connections"].get(pin, []):
                assert bit not in drivers
                drivers[bit] = (i, pin)
    edges = []
    for i, cell in enumerate(cells):
        for pin in specs[cell["type"]]["inputs"]:
            bits = cell["connections"][pin]
            assert len(bits) == 1
            bit = bits[0]
            if bit in drivers:
                u, sp = drivers[bit]
                edges.append([u, i, sp, pin])
                features[u][4] += 1
                features[i][7] += 1
            elif bit in pi:
                features[i][2] += 1
            else:
                assert bit in {"0", "1"}
                features[i][3] += 1
    for bit in po:
        features[drivers[bit][0]][5] += 1
    indeg, children, depth = [0] * len(cells), defaultdict(list), [1] * len(cells)
    for u, v, _, _ in edges:
        indeg[v] += 1
        children[u].append(v)
    queue = deque(i for i, n in enumerate(indeg) if not n)
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        for v in children[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indeg[v] -= 1
            if not indeg[v]:
                queue.append(v)
    assert visited == len(cells)
    for i, d in enumerate(depth):
        features[i][6] = d
    graph = row["graph"]
    assert Counter(types) == Counter(graph["cell_types"])
    assert len(edges) == len(graph["edges"])
    assert sorted((t, f) for t, f in zip(types, features)) == sorted((t, f) for t, f in zip(graph["cell_types"], graph["node_features"]))
    assert graph_signature(types, features, edges) == graph["structure_fingerprint"]
    return {"id": row["id"], "passed": True, "cells": len(cells), "cell_pin_edges": len(edges)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "run_20261025")
    args = p.parse_args()
    rows = load_jsonl(args.root / "dataset/dataset.jsonl")
    specs = load_specs()
    selected = []
    for source in ("real", "real_stitch", "frequency_stitch", "elda_stitch"):
        selected += [r for r in rows if r["source"] == source][:2]
    out = args.root / "independent_graph_checks"
    result = [verify(r, out / r["id"], specs) for r in selected]
    write(out / "summary.json", {"tested": len(result), "passed": sum(r["passed"] for r in result), "checks": result})
    print(json.dumps(result))
