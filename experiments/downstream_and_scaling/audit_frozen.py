#!/usr/bin/env python3
"""Read-only audit of the submission's frozen attempts. Python stdlib only."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

WORK = Path(__file__).resolve().parents[3]
REPO = WORK / "ELDA"
HF = WORK / "ELDA_HF/artifacts"
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def complete(r):
    fields = ("token_decode_valid", "section_complete", "EOS_validity",
              "cell_table_valid", "demand_table_valid", "source_table_valid",
              "source_load_full_coverage", "demand_exactly_once")
    return all(r.get(k) for k in fields) and not any(
        r.get(k, 0) for k in ("source_budget_violation", "same_cell_same_net_reuse"))


def payload_feature(p):
    """Same undirected simple graph as decode_source_net; keep all source nodes."""
    cells = {c["cell_id"]: i for i, c in enumerate(p["cells"])}
    demands = {d["demand_id"]: d for d in p["demands"]}
    sources = {s["source_id"]: s for s in p["sources"]}
    nodes = {sid: len(cells) + i for i, sid in enumerate(sources)}
    adj = [set() for _ in range(len(cells) + len(sources))]
    for sid, s in sources.items():
        if s["source_kind"] == "CELL_OUTPUT":
            a, b = cells[s["source_cell_id"]], nodes[sid]
            adj[a].add(b)
            adj[b].add(a)
    for net in p["source_nets"]:
        for chunk in net.get("chunks", []):
            for did in chunk["demand_ids"]:
                a, b = cells[demands[did]["load_cell_id"]], nodes[net["source_id"]]
                adj[a].add(b)
                adj[b].add(a)
    seen, sizes = set(), []
    for i in range(len(adj)):
        if i in seen:
            continue
        seen.add(i)
        stack, size = [i], 0
        while stack:
            u = stack.pop()
            size += 1
            for v in adj[u] - seen:
                seen.add(v)
                stack.append(v)
        sizes.append(size)
    return {"node_count": len(adj), "component_count": len(sizes),
            "degrees": list(map(len, adj)), "lcc_ratio": max(sizes, default=0) / max(len(adj), 1)}


def w1(a, b):
    if not a or not b:
        return None
    ca, cb = Counter(a), Counter(b)
    points = sorted(ca.keys() | cb.keys())
    xprev, cdfa, cdfb, area = points[0], 0., 0., 0.
    for x in points:
        area += abs(cdfa - cdfb) * (x - xprev)
        cdfa += ca[x] / len(a)
        cdfb += cb[x] / len(b)
        xprev = x
    return area


def audit_attempts(out):
    summaries, flat, features = {}, [], {}
    for method in ("ELDA", "FrequencySampler", "ELDA_Syntax", "ELDA_Unconstrained"):
        root = HF / "attempts" / method
        directories = sorted((root / "attempts").glob("attempt_*"))
        assert [p.name for p in directories] == [f"attempt_{i:04d}" for i in range(1024)]
        rows, feats = [], []
        for directory in directories:
            r = read(directory / "report.json")
            assert int(r["attempt"]) == int(directory.name.split("_")[-1])
            if complete(r):
                feats.append({"path": str(directory), "feature": payload_feature(read(directory / "payload.json"))})
            row = {"method": method, "attempt": r["attempt"],
                   "EOS": bool(r.get("EOS_validity")), "object_complete": bool(complete(r)),
                   "strict_pass": bool(r.get("strict_pass")),
                   "yosys_valid": bool(r.get("yosys_valid")),
                   "verilog_exists": (directory / "candidate.verify_only.v").is_file(),
                   "length": r.get("sequence_length"), "seconds": r.get("generation_seconds"),
                   "cell_count": r.get("cell_count"), "failure": r.get("failure_stage") or "success",
                   "error": r.get("error", ""), "max_length_flag": r.get("max_length_termination", r.get("max_length_terminated"))}
            rows.append(row)
            flat.append(row)
        summary = {"attempts": len(rows), "consecutive_indices": True,
                   **{k: sum(r[k] for r in rows) for k in ("EOS", "object_complete", "strict_pass", "yosys_valid", "verilog_exists")},
                   "failures": dict(Counter(r["failure"] for r in rows)),
                   "length_equals_24576": sum(r["length"] == 24576 for r in rows),
                   "generation_seconds_sum": sum(r["seconds"] or 0 for r in rows),
                   "raw_generation_report": read(root / "generation_report.json"),
                   "run_metadata": read(root / "run_metadata.json")}
        summaries[method] = summary
        features[method] = feats
        with (out / f"features_{method}.jsonl").open("w") as f:
            for row in feats:
                f.write(json.dumps(row) + "\n")
    write(out / "attempt_audit.json", summaries)
    write_csv(out / "attempt_audit.csv", flat)
    return features


def metric_audit(out, features):
    folder = REPO / "paper/reports/final_baseline"
    cache = folder / "phase10_6_main_graph_quality_table/unified_dedup11390_cache_v1"
    native = folder / "phase10_8_endpoint_fidelity_main_table/native_v61_reference_rows_dedup11390.jsonl"
    load = lambda p: [json.loads(line) for line in p.open() if line.strip()]
    rawref, nativeref = load(cache / "reference_dedup11392.jsonl"), load(native)
    groups = [("raw_cell_net", rawref, name, load(cache / fn)) for name, fn in (
        ("AutoGraph", "generated_autograph_labeled_llama_s_e20_best.jsonl"),
        ("G2PT", "generated_g2pt_labeled_e25_best.jsonl"),
        ("DiGress", "generated_digress_full.jsonl"))]
    groups += [("native_ELDA", nativeref, name, rows) for name, rows in features.items()]
    result = []
    for view, reference, name, generated in groups:
        # Frozen cache stores all loadable outputs; preserve and expose failures.
        reference = [r for r in reference if r.get("feature") and not r.get("error")]
        generated = [r for r in generated if r.get("feature") and not r.get("error")]
        rc = [r["feature"]["component_count"] for r in reference]
        gc = [r["feature"]["component_count"] for r in generated]
        rr = [r["feature"]["component_count"] / r["feature"]["node_count"] for r in reference if r["feature"]["node_count"]]
        gr = [r["feature"]["component_count"] / r["feature"]["node_count"] for r in generated if r["feature"]["node_count"]]
        result.append({"view": view, "method": name, "reference_n": len(reference), "generated_n": len(generated),
                       "reference_component_mean": mean(rc), "components_W1": w1(rc, gc),
                       "frozen_normalization_W1": w1(rc, gc) / max(mean(rc), 1),
                       "bounded_C_over_N_W1": w1(rr, gr), "reference_sha256": sha(native if view == "native_ELDA" else cache / "reference_dedup11392.jsonl")})
    assert w1([0], [1]) == 1 and w1([0, 1], [0, 1]) == 0
    assert all(0 <= r["bounded_C_over_N_W1"] <= 1 for r in result)
    write_csv(out / "component_metric_audit.csv", result)
    write(out / "metric_views.json", {"note": "Raw and native reference views differ; rows across these views are not a harmonized comparison.",
                                      "raw_reference_n": len(rawref), "native_reference_n": len(nativeref)})


def interface_probe(out):
    path = REPO / "release/ELDA_Code_Data_Supplement/src/elda/supplement/materialize.py"
    spec = importlib.util.spec_from_file_location("frozen_materializer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = {"source_id": "SOURCE_0", "source_kind": "CELL_OUTPUT", "source_cell_id": "CELL_0", "source_pin": "Z", "used_fanout": 1}
    payload = {"cells": [{"cell_id": "CELL_0", "cell_type": "BUF_X1"}, {"cell_id": "CELL_1", "cell_type": "BUF_X1"}],
               "demands": [{"demand_id": "DEMAND_0", "load_cell_id": "CELL_0", "load_pin": "A"},
                           {"demand_id": "DEMAND_1", "load_cell_id": "CELL_1", "load_pin": "A"}],
               "sources": [source, {**source, "source_id": "SOURCE_1", "source_cell_id": "CELL_1", "used_fanout": 0},
                           {"source_id": "SOURCE_2", "source_kind": "BOUNDARY_SOURCE"}],
               "source_nets": [{"source_id": "SOURCE_0", "chunks": [{"demand_ids": ["DEMAND_1"]}]},
                               {"source_id": "SOURCE_1", "chunks": []},
                               {"source_id": "SOURCE_2", "chunks": [{"demand_ids": ["DEMAND_0"]}]}],
               "requested_PO_bindings_probe_only": {"y": "SOURCE_0", "z": "SOURCE_1"}}
    library = {"BUF_X1": {"inputs": ["A"], "outputs": ["Z"]}}
    out.mkdir(parents=True, exist_ok=True)
    info = module.emit_structural_verilog(payload, library, out / "supplement_shared_source.v")
    # Exercise the exact production emitter independently of its unused torch imports.
    prod = REPO / "tools/export_v2_pin_slot_strict.py"
    tree = ast.parse(prod.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"emit_strict", "_spec"}]
    namespace = {"Path": Path, "Dict": dict, "List": list}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(prod), "exec"), namespace)
    records = [{"cell_name": "BUF_X1", "gate_idx": 0, "pin_to_net": {"A": "a", "Z": "shared"}},
               {"cell_name": "BUF_X1", "gate_idx": 1, "pin_to_net": {"A": "shared", "Z": "leaf"}}]
    namespace["emit_strict"](records, {"shared": [0], "leaf": [1]}, {"a": [0], "shared": [1]},
                              output_path=out / "production_shared_source.v", module_name="probe", liberty=library, multidriver_policy="error")
    report = {"supplement": info, "production_shared_source_exported_as_PO": bool(re.search(r"output\s+shared\s*;", (out / "production_shared_source.v").read_text())),
              "supplement_shared_source_exported_as_PO": bool(re.search(r"output\s+source_net_0\s*;", (out / "supplement_shared_source.v").read_text())),
              "meaning": "Both emitters omit the internally loaded source from module outputs. The added probe-only PO dictionary is not part of the frozen schema and is ignored.",
              "production_execution": "Exact emit_strict and _spec function ASTs, no edits; no graph reconstruction was exercised.",
              "source_files_sha256": {str(path): sha(path), str(prod): sha(prod)}}
    write(out / "interface_probe.json", report)


def inventory(out):
    invpath = HF / "manifests/design_inventory.csv"
    rows = list(csv.DictReader(invpath.open()))
    families = {}
    for r in rows:
        families.setdefault(r["Base family"], set()).add(r["Split"])
    write(out / "split_inventory.json", {"inventory_sha256": sha(invpath), "designs": len(rows), "families": len(families),
          "families_by_split": dict(Counter(next(iter(v)) for v in families.values() if len(v) == 1)),
          "cross_split_family_names": {k: sorted(v) for k, v in families.items() if len(v) > 1},
          "checkpoint_manifest": read(WORK / "ELDA_HF/checkpoints/MANIFEST.json"),
          "split_summary": read(REPO / "data_manifests/elda/split_summary.json")})


def audit_ledgers(out):
    summaries, flat = {}, []
    for method in ("ELDA", "FrequencySampler", "ELDA_Syntax", "ELDA_Unconstrained"):
        root = HF / "attempts" / method
        rows = list(csv.DictReader((root / "attempts.csv").open()))
        assert sorted(int(r["attempt"]) for r in rows) == list(range(1024))
        assert {p.name for p in (root / "attempts").glob("attempt_*")} == {f"attempt_{i:04d}" for i in range(1024)}
        counts = {k: sum(r.get(k, "").lower() == "true" for r in rows) for k in
                  ("EOS_validity", "strict_pass", "yosys_valid", "token_decode_valid", "verify_only_export_pass")}
        summaries[method] = {"attempts": len(rows), "consecutive_indices": True,
                             "ledger_sha256": sha(root / "attempts.csv"), "counts": counts,
                             "length_equals_24576": sum(r.get("sequence_length") == "24576" for r in rows),
                             "errors": dict(Counter(r.get("error", "") for r in rows if r.get("error"))),
                             "failure_stages": dict(Counter(r.get("failure_stage") or "success" for r in rows)),
                             "raw_generation_report": read(root / "generation_report.json"),
                             "verification_scope": "All attempt ledger rows and directory indices; individual report contents not all re-read in ledger-only mode."}
        flat.extend({"method": method, **r} for r in rows)
    write(out / "ledger_audit.json", summaries)
    # Ledger schemas differ, so use union of columns.
    fields = sorted({k for r in flat for k in r})
    with (out / "ledger_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "audit")
    parser.add_argument("--ledger-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.ledger_only:
        audit_ledgers(args.out)
    else:
        features = audit_attempts(args.out)
        metric_audit(args.out, features)
    interface_probe(args.out / "interface")
    inventory(args.out)
    print(json.dumps({"out": str(args.out), "status": "complete"}))


if __name__ == "__main__":
    main()
