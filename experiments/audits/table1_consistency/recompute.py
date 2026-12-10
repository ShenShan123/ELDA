#!/usr/bin/env python3
"""Recompute Table I baseline columns from ONE set of repaired netlists: the reassessment run
(run_20261028_completion_reassessment), i.e. the unchanged repair algorithm applied to the exact Table I cohorts
(DiGress epoch 20). Same definitions as the paper:
  repairs per 100 input pins = mean(repair_op_count) / mean(required_demand_count) * 100 over attempts with a netlist
  connections kept           = sum(intersection) / sum(before) of incidence (micro retention)
  loop-free                  = fraction of the 1,024 attempts whose repaired netlist has no combinational loop
  cell-type TV               = TV of pooled library-cell histograms vs the 11,390 real test circuits
Output: results.json"""
import json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
RA = HERE.parent / "downstream_and_scaling/run_20261028_completion_reassessment"
sys.path.insert(0, str(HERE.parent / "fidelity_celltype_depth_20261116"))
import compute as fid

def main():
    real = json.loads((HERE.parent / "fidelity_celltype_depth_20261116/results.json").read_text())
    rows = [json.loads(l) for l in open(RA / "candidates.jsonl")]
    # real cell-type histogram: recompute quickly from the cached fidelity run is not stored; rebuild from payloads
    sys.path.insert(0, str(fid.BASE / "scripts"))
    from compute_unified_dedup11392_reference_metrics import dedup_reference_paths
    from multiprocessing import Pool
    with Pool(16) as pool:
        ref = pool.map(fid.measure, [("real", p) for p in dedup_reference_paths()], chunksize=32)
    ref_types = Counter()
    for r in ref: ref_types.update(r["types"])
    out = {}
    for m in ("AutoGraph", "G2PT", "DiGress"):
        rs = [r for r in rows if r["method"] == m]
        have = [r for r in rs if r.get("post_available") and r.get("verilog_path")]
        ops = [r["repair_counts"]["repair_op_count"] for r in have]
        dem = [r["repair_counts"]["required_demand_count"] for r in have]
        inc_b = sum(r["incidence_change"]["before"] for r in have if r.get("incidence_change"))
        inc_i = sum(r["incidence_change"]["intersection"] for r in have if r.get("incidence_change"))
        with Pool(16) as pool:
            meas = pool.map(fid.measure, [("verilog", r["verilog_path"]) for r in have], chunksize=8)
        types = Counter()
        for x in meas:
            if x["ok"]: types.update(x["types"])
        out[m] = dict(attempts=len(rs), netlists=len(have),
                      repairs_per_100_pins=100 * (sum(ops) / len(ops)) / (sum(dem) / len(dem)),
                      connections_kept=inc_i / inc_b if inc_b else None,
                      loop_free=sum(1 for x in meas if x["ok"] and x["depth"] is not None) / len(rs),
                      cell_type_tv=fid.tv(types, ref_types),
                      parse_failures=sum(not x["ok"] for x in meas))
        print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[m].items()}, flush=True)
    (HERE / "results.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
