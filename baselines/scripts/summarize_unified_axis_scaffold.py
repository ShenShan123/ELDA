#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(value):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--v62-audit",required=True);ap.add_argument("--v62-design-report",required=True);ap.add_argument("--baseline-summary",required=True);ap.add_argument("--out-dir",required=True);args=ap.parse_args()
    v=json.loads(Path(args.v62_audit).read_text());vd=json.loads(Path(args.v62_design_report).read_text());b=json.loads(Path(args.baseline_summary).read_text())
    rr=v["repair"];post=v["distribution"]["post_adapter_assembled_design"];st=v["candidate_stability"]
    rows=[{
        "method":"V6.2 coarse Profile LM","protocol_role":"fair coarse-conditioned method",
        "native_strict":st["success_at_1"],"representation_ops":rr["representation_ops"],"boundary_mismatch":rr["native_boundary_mismatch"],"boundary_mismatch_rate":rr["boundary_mismatch_rate"],"adapter_ops":rr["interface_adapter_ops"],"adapter_ops_per_100_boundary":rr["adapter_ops_per_100_boundary"],"adapter_ops_per_partition":rr["adapter_ops_per_partition"],"exporter_ops":rr["exporter_ops"],"system_ops":rr["system_ops"],"full_verilog":vd["assembled_verilog"],"assembled_yosys":vd["yosys_check"],"degree_TV":post["degree_TV"],"fanout_TV":post["full_design_fanout_TV"],
    }]
    for row in b["rows"]:
        rows.append({k:row[k] for k in ["method","native_strict","representation_ops","boundary_mismatch","boundary_mismatch_rate","adapter_ops","adapter_ops_per_100_boundary","adapter_ops_per_partition","exporter_ops","system_ops","full_verilog","assembled_yosys","degree_TV","fanout_TV"]}|{"protocol_role":"generic graph baseline; fixed disjoint 64-candidate block and deterministic semantic projector"})
    required=rr["required_boundary_attachments"]
    for row in rows:
        row["representation_ops_per_100_boundary"]=100*row["representation_ops"]/max(required,1)
        row["system_ops_per_100_boundary"]=100*row["system_ops"]/max(required,1)
    oracle={"method":"V6.1 exact-table","protocol_role":"Oracle-conditioned assembly upper bound; not run on this axis scaffold","native_strict":None,"representation_ops":None,"boundary_mismatch":None,"boundary_mismatch_rate":None,"adapter_ops":None,"adapter_ops_per_100_boundary":None,"adapter_ops_per_partition":None,"exporter_ops":None,"system_ops":None,"full_verilog":None,"assembled_yosys":None,"degree_TV":None,"fanout_TV":None,"representation_ops_per_100_boundary":None,"system_ops_per_100_boundary":None}
    payload={"version":"unified_axis_scaffold_comparison_v1","design":"verilog_axis_axis_frame_length_adjust","required_boundary_attachments":required,"repair_formula":"R_system = R_representation + R_interface + R_exporter","rows":rows,"oracle_reference":oracle,"fairness_notes":["All non-oracle rows use the same held-out axis scaffold and visible boundary contract.","Generic baselines receive coarse ranges and the visible interface through a fixed 64-candidate condition-only selector; unavailable semantic fields are deterministically projected and counted as representation ops.","V6.2 selection is first strict+partition-Yosys in fixed order; no target-similarity ranking.","V6.1 exact-table is excluded from the fair table because the same-design oracle run is unavailable and exact tables exceed the fair information contract."]}
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True);(out/"unified_axis_scaffold_comparison.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    cols=[("Method","method"),("Native strict@1 ↑","native_strict"),("Representation ops/100 boundary ↓","representation_ops_per_100_boundary"),("Boundary mismatch rate ↓","boundary_mismatch_rate"),("Adapter ops/100 boundary ↓","adapter_ops_per_100_boundary"),("Exporter ops ↓","exporter_ops"),("System ops/100 boundary ↓","system_ops_per_100_boundary"),("Full Verilog ↑","full_verilog"),("Assembled Yosys ↑","assembled_yosys"),("Degree TV ↓","degree_TV"),("Fanout TV ↓","fanout_TV")]
    lines=["# Unified axis-scaffold comparison","","| "+" | ".join(x for x,_ in cols)+" |","|"+"|".join("---" if k=="method" else "---:" for _,k in cols)+"|"]
    for row in rows:lines.append("| "+" | ".join(fmt(row[k]) for _,k in cols)+" |")
    lines += ["","V6.1 exact-table is not inserted as a numeric fair-baseline row. It is an oracle-conditioned upper bound and no same-design axis oracle assembly is available."]
    (out/"unified_axis_scaffold_comparison.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(payload,indent=2,sort_keys=True))


if __name__=="__main__":main()
