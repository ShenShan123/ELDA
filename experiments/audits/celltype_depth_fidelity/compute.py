#!/usr/bin/env python3
"""Cell-type and logic-depth fidelity for the Table I methods (2026-11-16). Metrics fixed before any result:

* Cell-type TV: total variation distance between the pooled library-cell histograms (full cell names, e.g. NAND2_X1)
  of a method's circuits and of the 11,390 deduplicated real test circuits.
* Logic-depth W1: per circuit, the longest path counted in combinational cells, where paths start at primary inputs,
  constants or register outputs and stop at register inputs or circuit outputs (registers: DFF*, SDFF*, DLH*, DLL*,
  TLAT*, CLKGATE*). W1 = Wasserstein-1 distance between the per-circuit depth distributions of method and reference.
  Circuits whose combinational graph has a cycle get no depth and are counted separately.

Sources: real test circuits and ELDA from their Source-Demand payloads; graph generators from the Verilog produced by
the repair procedure (all 1,024 attempts each). ELDA is also measured from its exported Verilog as a parser check.
Every circuit of every method is included. Output: results.json"""
import json, re, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

BASE = Path("/path/to/eda_synthesis_baselines")
ELDA_RUN = BASE / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts"
REPAIRED = BASE / "reports/final_baseline/deterministic_repair_burden_20260630/models"
SEQ = re.compile(r"^(DFF|SDFF|DLH|DLL|TLAT|CLKGATE)")
OUT = Path(__file__).resolve().parent


def depth_of(cell_types, edges, n_start_edges=None):
    """cell_types: {cell: type}; edges: set of (driver_cell, load_cell) between cells. Returns longest combinational
    path in cells, or None if the combinational graph is cyclic."""
    comb = {c for c, t in cell_types.items() if not SEQ.match(t)}
    succ, indeg = defaultdict(list), Counter()
    for a, b in edges:
        if a in comb and b in comb:
            succ[a].append(b); indeg[b] += 1
    depth = {c: 1 for c in comb}
    queue = [c for c in comb if indeg[c] == 0]
    seen = 0
    while queue:
        c = queue.pop(); seen += 1
        for d in succ[c]:
            depth[d] = max(depth[d], depth[c] + 1)
            indeg[d] -= 1
            if indeg[d] == 0:
                queue.append(d)
    if seen != len(comb):
        return None
    return max(depth.values(), default=0)


def from_payload(payload):
    cells = {c["cell_id"]: c["cell_type"] for c in payload["cells"]}
    load = {d["demand_id"]: d["load_cell_id"] for d in payload["demands"]}
    src_cell = {s["source_id"]: s.get("source_cell_id") for s in payload["sources"] if s.get("source_kind") == "CELL_OUTPUT"}
    edges = set()
    for net in payload["source_nets"]:
        a = src_cell.get(net["source_id"])
        if a is None:
            continue
        for ch in net["chunks"]:
            for d in ch["demand_ids"]:
                if d in load:
                    edges.add((a, load[d]))
    return cells, edges


INST = re.compile(r"^\s*(\w+)\s+(\\?[\w$\[\]\.]+)\s*\((.*?)\);", re.S | re.M)
PIN = re.compile(r"\.(\w+)\s*\(\s*([^()]*?)\s*\)")


def from_verilog(text):
    dirs = {}
    for m in re.finditer(r"module\s+(\w+)\s*\(([^)]*)\);(.*?)endmodule", text, re.S):
        body = m.group(3)
        if "(* blackbox *)" in text[max(0, m.start() - 20):m.start()] or not re.search(r"^\s*\w+\s+\w+\s*\(", body, re.M):
            dirs[m.group(1)] = {p: d for d, p in re.findall(r"(input|output)\s+(\w+)\s*;", body)}
    top = [m for m in re.finditer(r"module\s+(\w+)\s*\(([^)]*)\);(.*?)endmodule", text, re.S) if m.group(1) not in dirs]
    body = top[-1].group(3)
    alias = {}
    for lhs, rhs in re.findall(r"assign\s+(\S+)\s*=\s*(\S+)\s*;", body):
        alias[lhs] = rhs
    def root(n):
        while n in alias and alias[n] != n:
            n = alias[n]
        return n
    cells, driver, loads = {}, {}, defaultdict(list)
    for m in INST.finditer(body):
        typ, name = m.group(1), m.group(2)
        if typ not in dirs:
            continue
        cells[name] = typ
        for pin, net in PIN.findall(m.group(3)):
            if not net:
                continue
            net = root(net)
            if dirs[typ].get(pin) == "output":
                driver[net] = name
            elif dirs[typ].get(pin) == "input":
                loads[net].append(name)
    edges = {(driver[n], l) for n, ls in loads.items() if n in driver for l in ls}
    return cells, edges


def measure(job):
    kind, path = job
    try:
        if kind == "payload":
            cells, edges = from_payload(json.loads(Path(path).read_text()))
        elif kind == "verilog":
            cells, edges = from_verilog(Path(path).read_text())
        else:  # real .pt -> payload through the frozen tokenizer
            cells, edges = from_payload(real_payload(path))
        return dict(ok=True, types=Counter(cells.values()), depth=depth_of(cells, edges), n=len(cells))
    except Exception as e:  # recorded, never dropped silently
        return dict(ok=False, error=f"{type(e).__name__}: {e}", path=path)


_TOK = None
def real_payload(path):
    global _TOK
    import torch
    if _TOK is None:
        sys.path.insert(0, str(BASE / "scripts"))
        from compute_unified_dedup11392_reference_metrics import worker_tokenizer
        _TOK = worker_tokenizer()
    raw = torch.load(path, map_location="cpu", weights_only=False)
    payload, _ = _TOK.parse_tokens(_TOK(raw))
    return payload


def summarize(rows):
    ok = [r for r in rows if r["ok"]]
    types = Counter()
    for r in ok:
        types.update(r["types"])
    depths = [r["depth"] for r in ok if r["depth"] is not None]
    return dict(n=len(rows), ok=len(ok), failed=len(rows) - len(ok), cyclic=sum(r["depth"] is None for r in ok),
                types=types, depths=depths, errors=[r for r in rows if not r["ok"]][:5])


def tv(p, q):
    sp, sq = sum(p.values()), sum(q.values())
    return 0.5 * sum(abs(p[k] / sp - q[k] / sq) for k in set(p) | set(q))


def w1(a, b):
    import numpy as np
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(np.array(a, float), np.array(b, float)))


def main():
    sys.path.insert(0, str(BASE / "scripts"))
    from compute_unified_dedup11392_reference_metrics import dedup_reference_paths
    jobs = {
        "Real (test)": [("real", p) for p in dedup_reference_paths()],
        "ELDA": [("payload", str(p / "payload.json")) for p in sorted(ELDA_RUN.iterdir())],
        "ELDA (Verilog check)": [("verilog", str(p / "candidate.verify_only.v")) for p in sorted(ELDA_RUN.iterdir())],
    }
    for m in ("autograph", "g2pt", "digress"):
        jobs[m] = [("verilog", str(p)) for p in sorted((REPAIRED / m / "attempts").glob("*/candidate.repaired.v"))]
    res = {}
    with Pool(16) as pool:
        for name, js in jobs.items():
            res[name] = summarize(pool.map(measure, js, chunksize=16))
            print(name, {k: res[name][k] for k in ("n", "ok", "failed", "cyclic")}, flush=True)
    ref = res["Real (test)"]
    import numpy as np
    out = {}
    for name, r in res.items():
        out[name] = dict(n=r["n"], ok=r["ok"], failed=r["failed"], cyclic=r["cyclic"],
                         cell_type_tv=tv(r["types"], ref["types"]),
                         logic_depth_w1=w1(r["depths"], ref["depths"]) if r["depths"] else None,
                         depth_median=float(np.median(r["depths"])) if r["depths"] else None,
                         depth_p90=float(np.percentile(r["depths"], 90)) if r["depths"] else None,
                         errors=r["errors"])
        print(f"{name:22s} cellTV={out[name]['cell_type_tv']:.3f}  depthW1={out[name]['logic_depth_w1']}  "
              f"median={out[name]['depth_median']} p90={out[name]['depth_p90']}  cyclic={r['cyclic']} failed={r['failed']}")
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
