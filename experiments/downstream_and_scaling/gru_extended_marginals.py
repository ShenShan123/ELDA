"""Prespecified full native marginal table supplement, using legacy definitions."""
from __future__ import annotations

import argparse
import ast
import datetime
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

import gru_endpoint_pilot as pilot
from audit_frozen import HERE, HF, complete, payload_feature, read, sha, w1, write, write_csv
from correct_evaluation_views import NATIVE
from gru_sd_extended import OUT, SEEDS, seed_root


LEGACY = HERE.parents[1] / "paper/scripts/compute_dedup_reference_sensitivity.py"


def freeze():
    path = OUT / "marginal_supplement_protocol.json"
    p = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "scope": "Supplement all native-view marginal statistics before any extended-model generation; no new model/seed selection",
         "methods": ["ELDA", "FrequencySampler", *[f"GRU_SD_{s}" for s in SEEDS]],
         "population": "Same256 attempts/method as main extension; all native-complete and first common complete-n, both reported",
         "definitions": "Execute unchanged AST definitions of native graph features/source-load histograms from the legacy evaluation script",
         "metrics": ["density W1", "source-kind/internal-demand-fanout TV", "type-mixing hA2 generated/reference mean ratio (target1)", "node-count W1", "edge-count W1"],
         "selection": "All supplementary metrics reported regardless of direction; no pooled raw/native ranking",
         "sources_sha256": {str(f): sha(f) for f in (Path(__file__), LEGACY, OUT / "frozen_protocol.json",
               NATIVE / "native_v61_reference_rows_dedup11390.jsonl")}}
    assert not (OUT / "all_models_selected.json").exists()
    if path.exists():
        assert {k: v for k, v in read(path).items() if k != "created_utc"} == {k: v for k, v in p.items() if k != "created_utc"}
    else:
        write(path, p)


def functions():
    tree = ast.parse(LEGACY.read_text())
    names = {"scalar_labels", "graph_feature_payload", "components", "h_a2", "fanout_bin", "normalize_source_type", "source_load_hist", "tv"}
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    body += [node for node in tree.body if (isinstance(node, ast.FunctionDef) and node.name in names)
             or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FANOUT_BINS" for t in node.targets))]
    namespace = {"Counter": Counter, "deque": deque}
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, str(LEGACY), "exec"), namespace)
    assert all(name in namespace for name in names)
    return namespace


def run():
    import json
    p = read(OUT / "marginal_supplement_protocol.json")
    assert all(sha(f) == h for f, h in p["sources_sha256"].items())
    assert read(OUT / "independent_audit.json")["passed"]
    fns = functions()
    pilot.runtime()
    reference = [json.loads(line) for line in (NATIVE / "native_v61_reference_rows_dedup11390.jsonl").read_text().splitlines()]
    reference_hist = Counter()
    for row in reference:
        reference_hist.update({tuple(k.split("|", 1)): v for k, v in row["fanout_hist"].items()})
    rfs = [r["feature"] for r in reference]
    common = read(OUT / "evaluation_results.json")["common_completed_n"]
    tables, audits = [], []
    bases = {"ELDA": HF / "attempts/ELDA", "FrequencySampler": HF / "attempts/FrequencySampler"}
    bases.update({f"GRU_SD_{s}": seed_root(s) for s in SEEDS})
    for method, base in bases.items():
        fs, histograms = [], []
        for i in range(256):
            directory = base / "attempts" / f"attempt_{i:04d}"
            if not complete(read(directory / "report.json")):
                continue
            graph = torch.load(directory / "decoded_graph.pt", weights_only=False, map_location="cpu")
            payload = read(directory / "payload.json")
            feature = fns["graph_feature_payload"](graph)
            lightweight = payload_feature(payload)
            assert all(feature[k] == lightweight[k] for k in ("node_count", "degrees", "component_count", "lcc_ratio"))
            fs.append(feature)
            histograms.append(fns["source_load_hist"](payload))
        for population, count in (("all_native_complete", len(fs)), ("equal_complete_n", common)):
            generated = fs[:count]
            hist = sum(histograms[:count], Counter())
            ref_h = np.mean([r["h_a2"] for r in rfs if r["h_a2"] is not None])
            gen_h = np.mean([r["h_a2"] for r in generated if r["h_a2"] is not None])
            tables.append({"method": method, "population": population, "distribution_n": count,
                           "edge_density_W1": w1([r["edge_density"] for r in rfs], [r["edge_density"] for r in generated]),
                           "exact_source_kind_demand_fanout_TV": fns["tv"](reference_hist, hist),
                           "type_mixing_hA2_mean_ratio_target1": float(gen_h / ref_h),
                           "type_mixing_hA2_reference_mean": float(ref_h), "type_mixing_hA2_generated_mean": float(gen_h),
                           "node_count_W1": w1([r["node_count"] for r in rfs], [r["node_count"] for r in generated]),
                           "edge_count_W1": w1([r["edge_count"] for r in rfs], [r["edge_count"] for r in generated])})
        audits.append({"method": method, "native_objects": len(fs), "all_graph_payload_features_match": True})
    assert all(sha(path) == h for path, h in p["sources_sha256"].items())
    write_csv(OUT / "native_additional_marginals.csv", tables)
    write(OUT / "native_additional_marginals.json", {"rows": tables, "protocol_sha256": sha(OUT / "marginal_supplement_protocol.json"),
          "view": "Native source-demand only; source fanout counts internal input-pin demands, not supplied module-output bindings"})
    write(OUT / "marginal_supplement_audit.json", {"passed": True, "methods": audits,
          "legacy_function_definitions_executed_without_change": True,
          "supplement_frozen_before_extended_generation": (OUT / "marginal_supplement_protocol.json").stat().st_mtime_ns < (OUT / "all_models_selected.json").stat().st_mtime_ns})
    print(tables, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    globals()[args.action]()
