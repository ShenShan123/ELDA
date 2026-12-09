#!/usr/bin/env python3
"""Run generic graph baselines through the V6.2 axis scaffold protocol."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
for path in (ROOT, ROOT / "scripts", AUTOGRAPH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scaffold_replace_baseline_repaired_all import (  # noqa: E402
    collect_candidates, graph_profile, load_candidate, load_label_to_cell,
    load_pin_arities, load_pin_names,
)
from evaluate_real_scaffold_assembly_complete import (  # noqa: E402
    graph_features, normalized_tv, practical_export,
)
from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty, load_mapping, parse_liberty_pin_specs,
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def interval_distance(value: int, interval: list[float]) -> float:
    low, high = float(interval[0]), float(interval[1])
    if low <= value <= high:
        return 0.0
    return min(abs(value - low), abs(value - high)) / max(high - low + 1.0, 1.0)


def select_fixed64(model: str, schedule: dict[str, Any], pin_arities, pin_names, net_id: int, boundary_id: int):
    paths = collect_candidates(model)
    indexed = {}
    for path in paths:
        groups = re.findall(r"(\d+)", path.stem)
        if groups:
            indexed[int(groups[-1])] = path
    selected = {}
    audits = []
    for row in schedule["partitions"]:
        pid = int(row["partition_id"])
        scored = []
        imports = sum(x["direction"] in {"IMPORT", "BIDIRECTIONAL"} for x in row["boundary_contract"])
        for ordinal in range(64):
            sample_index = pid * 64 + ordinal
            path = indexed.get(sample_index)
            if path is None:
                audits.append({"partition_id": pid, "ordinal": ordinal, "sample_index": sample_index, "path": None, "usable": False, "error": "candidate output missing"})
                continue
            try:
                graph = load_candidate(path)
                profile = graph_profile(graph, net_id, boundary_id, pin_arities, pin_names)
            except Exception as exc:
                audits.append({"partition_id": pid, "ordinal": ordinal, "sample_index": sample_index, "path": str(path), "usable": False, "error": str(exc)})
                continue
            cond = row["size_condition"]
            components = {
                "cell_range_distance": interval_distance(profile["cell_count"], cond["cell_count"]["train_frozen_range"]),
                "demand_range_distance": interval_distance(profile["demand_count"], cond["demand_count"]["train_frozen_range"]),
                "source_range_distance": interval_distance(profile["source_count"], cond["source_count"]["train_frozen_range"]),
                "visible_import_count_relative_error": abs(profile["boundary_count"] - imports) / max(imports, 1),
            }
            score = sum(components.values())
            scored.append((score, ordinal, path, graph, profile, components))
            audits.append({"partition_id": pid, "ordinal": ordinal, "sample_index": sample_index, "path": str(path), "usable": True, "condition_score": score, **components})
        if not scored:
            raise RuntimeError(f"{model} p{pid}: no usable candidate in fixed block")
        selected[pid] = min(scored, key=lambda item: (item[0], item[1]))
    return selected, audits, len(paths)


def assemble(manifest, schedule, selected, model, pin_arities, net_id: int, boundary_id: int):
    source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    records = {int(r["partition_id"]): r for r in manifest["partition_records"]}
    public = {int(r["partition_id"]): r for r in schedule["partitions"]}
    remove = set()
    for record in records.values():
        remove.update(map(int, record["original_gate_node_ids"])); remove.update(map(int, record["internal_net_node_ids"]))
    labels=[]; origins=[]; old_to_new={}
    def add(label, origin):
        idx=len(labels);labels.append(float(label));origins.append(origin);return idx
    for old,label in enumerate(source.x.reshape(-1).tolist()):
        if old not in remove: old_to_new[old]=add(label,f"scaffold:{old}")
    edges=[]
    for src,dst in source.edge_index.t().tolist():
        src,dst=int(src),int(dst)
        if src in old_to_new and dst in old_to_new: edges.append((old_to_new[src],old_to_new[dst]))
    representation=Counter(); interface=Counter(); parts=[]
    for pid in sorted(records):
        score, ordinal, path, graph, profile, score_parts = selected[pid]
        x=[int(v) for v in graph.x.reshape(-1).tolist()]; adj=[set() for _ in x]
        for src,dst in graph.edge_index.t().tolist():
            src,dst=int(src),int(dst)
            if src!=dst: adj[src].add(dst);adj[dst].add(src)
        boundaries=[i for i,v in enumerate(x) if v==boundary_id]
        nets=[i for i,v in enumerate(x) if v==net_id]
        gates=[i for i,v in enumerate(x) if v not in {net_id,boundary_id}]
        contract=public[pid]["boundary_contract"]
        imports=[r for r in contract if r["direction"] in {"IMPORT","BIDIRECTIONAL"}]
        exports=[r for r in contract if r["direction"] in {"EXPORT","BIDIRECTIONAL"}]
        # Generic graphs have no source/pin/role semantics. Deterministically
        # infer one output net per gate, then use canonical unique order.
        output_nets=[]
        for gate in gates:
            incident=sorted(n for n in adj[gate] if x[n]==net_id)
            if incident: output_nets.append(incident[0])
        output_nets=list(dict.fromkeys(output_nets))
        local={}
        targets=imports or contract
        for i,node in enumerate(boundaries):
            if targets: local[node]=old_to_new[int(targets[i%len(targets)]["scaffold_net_id"])]
        used=set()
        for target,node in zip(exports,output_nets):
            local[node]=old_to_new[int(target["scaffold_net_id"])];used.add(node)
        for node,label in enumerate(x):
            if node not in local: local[node]=add(-1 if label in {net_id,boundary_id} else label,f"{model}_p{pid}:{path.name}:{node}")
        before=len(edges)
        for src,dst in graph.edge_index.t().tolist(): edges.append((local[int(src)],local[int(dst)]))
        anchors=gates or list(range(len(x)))
        missing_import=max(0,len(imports)-len(boundaries)); missing_export=max(0,len(exports)-len(output_nets))
        for i in range(missing_import):
            target=imports[len(boundaries)+i]; anchor=anchors[i%len(anchors)]
            edges.append((old_to_new[int(target["scaffold_net_id"])],local[anchor]))
        for i in range(missing_export):
            target=exports[len(output_nets)+i];anchor=anchors[(i+missing_import)%len(anchors)]
            edges.append((local[anchor],old_to_new[int(target["scaffold_net_id"])]))
        cell_hist=Counter(v for v in x if v in pin_arities)
        required_pin_fields=sum((pin_arities[label][0]+pin_arities[label][1])*count for label,count in cell_hist.items())
        source_like=len(nets)+len(boundaries)
        representation.update({
            "pin_identity":required_pin_fields,
            "source_identity":source_like,
            "source_capacity":source_like,
            "boundary_role":len(boundaries),
            "assignment":int(graph.edge_index.size(1)),
        })
        extra=max(0,len(boundaries)-len(imports)); mapped_exports=min(len(exports),len(output_nets))
        interface.update({
            "missing":missing_import+missing_export,
            "extra":extra,
            "identity":len(boundaries)+mapped_exports,
            "role":len(boundaries)+mapped_exports,
            "synthetic":missing_import+missing_export,
        })
        parts.append({
            "partition_id":pid,"candidate_path":str(path),"fixed64_ordinal":ordinal,"condition_score":score,
            "condition_score_components":score_parts,"candidate_boundary_count":len(boundaries),
            "required_import_count":len(imports),"required_export_count":len(exports),
            "missing":missing_import+missing_export,"extra":extra,
        })
    seen=set();dedup=[]
    for edge in edges:
        if edge[0]==edge[1] or edge in seen:
            interface["dropped"]+=1;continue
        seen.add(edge);dedup.append(edge)
    interface.setdefault("dropped",0)
    hybrid=Data(x=torch.tensor(labels,dtype=source.x.dtype).reshape(-1,1),edge_index=torch.tensor(dedup,dtype=torch.long).t().contiguous(),edge_attr=torch.zeros(len(dedup),dtype=torch.long),scaffold_design_id=manifest["design_id"],scaffold_baseline_model=model,scaffold_node_origin=origins)
    return source,hybrid,dict(representation),dict(interface),parts


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--manifest",required=True);ap.add_argument("--schedule",required=True);ap.add_argument("--mapping",required=True);ap.add_argument("--models",default="autograph,g2pt,digress");ap.add_argument("--out-dir",required=True);ap.add_argument("--net-id",type=int,default=139);ap.add_argument("--boundary-id",type=int,default=140);args=ap.parse_args()
    manifest=torch.load(args.manifest,map_location="cpu",weights_only=False);schedule=json.loads(Path(args.schedule).read_text())
    label_to_cell=load_label_to_cell(Path(args.mapping));pin_arities=load_pin_arities(label_to_cell);pin_names=load_pin_names(label_to_cell)
    libpath=Path(default_nangate45_liberty());lib=parse_liberty_pin_specs(libpath);mapping=load_mapping(args.mapping)
    out=Path(args.out_dir);rows=[]
    for model in [x.strip() for x in args.models.split(",") if x.strip()]:
        selected,audits,pool_count=select_fixed64(model,schedule,pin_arities,pin_names,args.net_id,args.boundary_id)
        source,graph,representation,interface,parts=assemble(manifest,schedule,selected,model,pin_arities,args.net_id,args.boundary_id)
        model_out=out/model;model_out.mkdir(parents=True,exist_ok=True);graph_path=model_out/"assembled_graph.pt";torch.save(graph,graph_path)
        export=practical_export(model,graph,model_out/"verilog",label_to_cell=mapping,liberty=lib,liberty_path=libpath,yosys_bin="/opt/OpenROAD/oss-cad-suite/bin/yosys",use_edge_roles=False)
        got,ref=graph_features(graph),graph_features(source);required=sum(sum(x["direction"] in {"IMPORT","BIDIRECTIONAL"} for x in p["boundary_contract"])+sum(x["direction"] in {"EXPORT","BIDIRECTIONAL"} for x in p["boundary_contract"]) for p in schedule["partitions"])
        rep_ops=sum(representation.values());interface_ops=sum(interface.values());export_ops=int(export["materializer_repair_ops"])
        row={
            "method":model,"native_strict":0,"native_strict_reason":"generic graph has no native pin/source/role/assignment schema",
            "candidate_pool_count":pool_count,"selection":"best allowed-condition score within disjoint fixed block of 64; no held-out internal target fields",
            "representation_taxonomy":representation,"representation_ops":rep_ops,"interface_taxonomy":interface,"adapter_ops":interface_ops,
            "required_boundary_attachments":required,"boundary_mismatch":sum(p["missing"]+p["extra"] for p in parts),
            "boundary_mismatch_rate":sum(p["missing"]+p["extra"] for p in parts)/max(required,1),
            "adapter_ops_per_100_boundary":100*interface_ops/max(required,1),"adapter_ops_per_partition":interface_ops/len(parts),
            "exporter_ops":export_ops,"system_ops":rep_ops+interface_ops+export_ops,"full_verilog":int(export["verilog_emitted"]),"assembled_yosys":int(export["yosys"].get("yosys_check_pass",False)),
            "cell_count_relative_error":abs(got["cell_count"]-ref["cell_count"])/max(ref["cell_count"],1),"degree_TV":normalized_tv(got["degree_hist"],ref["degree_hist"]),"fanout_TV":normalized_tv(got["fanout_hist"],ref["fanout_hist"]),"lcc_abs_distance":abs(got["lcc_ratio"]-ref["lcc_ratio"]),"relative_components_distance":abs(got["component_count"]-ref["component_count"])/max(ref["component_count"],1),"partitions":parts,"export_report":export,
        }
        write_json(model_out/"unified_scaffold_report.json",row);write_json(model_out/"fixed64_candidate_audit.json",audits);rows.append(row)
    write_json(out/"unified_baseline_summary.json",{"version":"axis_scaffold_unified_baselines_v1","condition_policy":schedule["condition_policy"],"rows":rows})
    print(json.dumps([{k:r[k] for k in ["method","representation_ops","boundary_mismatch","adapter_ops","full_verilog","assembled_yosys","degree_TV","fanout_TV"]} for r in rows],indent=2))


if __name__=="__main__":main()
