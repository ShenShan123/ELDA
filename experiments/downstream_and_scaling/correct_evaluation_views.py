"""Recompute separate raw/native panels with train-only fixed kernel bandwidths.

Archived candidates are unchanged. No cross-view rank is produced.
"""
from __future__ import annotations

import csv
import io
import json
import multiprocessing
import random
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from audit_frozen import HERE, HF, REPO, WORK, complete, payload_feature, read, sha, w1, write, write_csv

ROOT = REPO / "paper/reports/final_baseline"
RAW = ROOT / "phase10_6_main_graph_quality_table/unified_dedup11390_cache_v1"
CACHE2 = RAW.parent / "unified_dedup11392_cache_v2"
NATIVE = ROOT / "phase10_8_endpoint_fidelity_main_table"
DATA = WORK / "data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD"
OUT = HERE / "run_20261025/evaluation_corrections"
_TOKENIZER = None


def rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def degree_vector(feature):
    result = np.bincount(np.minimum(np.asarray(feature["degrees"], dtype=int), 256), minlength=257).astype(float)
    return result / result.sum() if result.sum() else result


def train_sigma2(features):
    x = np.stack([degree_vector(f) for f in features])
    distances = np.sum((x[:, None] - x[None, :]) ** 2, axis=2)
    upper = distances[np.triu_indices(len(x), 1)]
    positive = upper[upper > 0]
    return float(np.median(positive)) if len(positive) else 1.0


def kernel_mean(x, y, sigma2):
    total = 0.
    ynorm = np.sum(y * y, axis=1)
    for start in range(0, len(x), 128):
        a = x[start:start + 128]
        distance = np.sum(a * a, axis=1)[:, None] + ynorm[None, :] - 2 * (a @ y.T)
        total += float(np.exp(-np.maximum(distance, 0) / (2 * sigma2)).sum())
    return total / (len(x) * len(y))


def mmd2(x, y, sigma2, reference_kernel=None):
    if not len(x) or not len(y):
        return None
    xx = kernel_mean(x, x, sigma2) if reference_kernel is None else reference_kernel
    return float(xx + kernel_mean(y, y, sigma2) - 2 * kernel_mean(x, y, sigma2))


def init_tokenizer():
    global _TOKENIZER
    import torch
    torch.set_num_threads(1)
    sys.path[:0] = [str(REPO), str(REPO / "tools")]
    from elda.datamodules.data.circuit_source_net_tokenizer import CircuitSourceNetTokenizer
    from elda.datamodules.data.circuit_pin_slot_tokenizer import PinSlotSpec
    from tools.export_assembled_graph_netlist import load_mapping, parse_liberty_pin_specs
    from stitch_sta_pilot import LIBERTY
    labels = load_mapping(DATA / "mapping_v61.txt")
    specs = parse_liberty_pin_specs(LIBERTY)
    pins = {k: PinSlotSpec(inputs=v["inputs"], outputs=v["outputs"], min_required_outputs=1 if v["outputs"] else 0)
            for k, v in specs.items()}
    meta = torch.load(DATA / "meta.pt", map_location="cpu", weights_only=False)
    _TOKENIZER = CircuitSourceNetTokenizer(max_length=24576, net_id=139, boundary_stub_id=140,
                                           label_to_cell=labels, pin_specs=pins)
    _TOKENIZER.set_num_nodes(int(meta["max_num_nodes"]))
    _TOKENIZER.set_pin_name_vocab(list(meta["pin_name_vocab"]))
    _TOKENIZER.set_num_node_and_edge_types(len(meta["cell_type_vocab"]), 0)


def training_native(path):
    import torch
    raw = subprocess.run(["cat", "--", path], capture_output=True, timeout=10, check=True).stdout
    graph = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    sequence = _TOKENIZER(graph)
    payload, report = _TOKENIZER.parse_tokens(sequence)
    return {"path": path, "feature": payload_feature(payload)}


def prepare_calibration():
    OUT.mkdir(exist_ok=True)
    train_paths = sorted(set((DATA / "train_source_clean.txt").read_text().splitlines()) - {""})
    selected = random.Random(20261025).sample(train_paths, 256)
    plan = {"view_policy": "Separate raw-cell/net and native Source-Demand panels; no cross-panel ranking",
            "metric": "Reference-mean-normalized component-count W1; W1(C/N) additionally reported under a distinct name",
            "kernel": "Gaussian biased MMD squared (V-statistic), including diagonal; degree bins 0..255 and >=256; graphwise L1-normalized histograms",
            "sigma2": "Median of strictly positive squared Euclidean distances over ALL unordered pairs in the same 256 strict-training objects, separately per graph view; fallback 1 only if all equal",
            "calibration_seed": 20261025, "training_objects": selected,
            "strict_train_list_sha256": sha(DATA / "train_source_clean.txt"),
            "generated_samples_used_for_calibration": False,
            "graph_views_share_a_numerical_sigma": False,
            "same_view_methods_share_one_sigma": True,
            "reference_count_expected": 11390, "attempts_per_method": 1024}
    protocol = OUT / "frozen_protocol.json"
    if protocol.exists():
        assert read(protocol) == plan
    else:
        write(protocol, plan)
    target = OUT / "native_training_calibration.jsonl"
    if not target.exists():
        with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn"), initializer=init_tokenizer) as executor:
            native = list(executor.map(training_native, selected))
        target.write_text("".join(json.dumps(r) + "\n" for r in native))
    native = rows(target)
    assert [r["path"] for r in native] == selected
    wanted, raw = set(selected), {}
    with (RAW / "train_source_clean_graph_profiles.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["path"] in wanted:
                assert not row["error"]
                raw[row["path"]] = row
    assert set(raw) == wanted
    write(OUT / "calibration.json", {"raw_sigma2": train_sigma2([raw[p]["feature"] for p in selected]),
          "native_sigma2": train_sigma2([r["feature"] for r in native]), "count_each": 256,
          "training_cache_sha256": sha(RAW / "train_source_clean_graph_profiles.jsonl"),
          "native_calibration_sha256": sha(target)})


def payload_row(task):
    method, attempt = task
    path = HF / "attempts" / method / "attempts" / f"attempt_{attempt:04d}" / "payload.json"
    raw = subprocess.run(["cat", "--", str(path)], capture_output=True, check=True, timeout=10).stdout
    return {"path": str(path), "feature": payload_feature(json.loads(raw))}


def summarize(view, reference, candidates, sigma2, legacy, counts):
    rf = [r["feature"] for r in reference]
    assert all(f["node_count"] > 0 for f in rf)
    x = np.stack([degree_vector(f) for f in rf])
    ref_kernel = kernel_mean(x, x, sigma2)
    ref_c = [f["component_count"] for f in rf]
    ref_mean = float(np.mean(ref_c))
    results = []
    for method, generated in candidates.items():
        features = [r["feature"] for r in generated]
        assert features and all(f["node_count"] > 0 for f in features)
        c = [f["component_count"] for f in features]
        y = np.stack([degree_vector(f) for f in features])
        cc = w1(ref_c, c)
        normalized = cc / max(ref_mean, 1.)
        assert abs(normalized - legacy[method]) < 1e-8, (method, normalized, legacy[method])
        results.append({"view": view, "method": method, "attempts": 1024, "distribution_n": len(features),
                        "distribution_coverage": len(features) / 1024, "strict_yosys_n": counts.get(method),
                        "reference_n": len(reference), "reference_component_mean": ref_mean,
                        "component_count_W1": cc, "refmean_component_count_W1": normalized,
                        "component_fraction_C_over_N_W1": w1([f["component_count"] / f["node_count"] for f in rf], [f["component_count"] / f["node_count"] for f in features]),
                        "degree_MMD2_fixed_train_sigma": mmd2(x, y, sigma2, ref_kernel), "degree_sigma2": sigma2,
                        "lcc_ratio_W1": w1([f["lcc_ratio"] for f in rf], [f["lcc_ratio"] for f in features])})
        print(json.dumps({"view": view, "method": method, **results[-1]}), flush=True)
    return results


def run():
    prepare_calibration()
    raw_ref_path = RAW / "reference_dedup11392.jsonl"
    native_ref_path = NATIVE / "native_v61_reference_rows_dedup11390.jsonl"
    raw_ref, native_ref = rows(raw_ref_path), rows(native_ref_path)
    assert len(raw_ref) == len(native_ref) == 11390
    assert {r["path"] for r in raw_ref} == {r["path"] for r in native_ref}
    assert not set(read(OUT / "frozen_protocol.json")["training_objects"]) & {r["path"] for r in raw_ref}
    raw_names = {"AutoGraph": "generated_autograph_labeled_llama_s_e20_best.jsonl",
                 "G2PT": "generated_g2pt_labeled_e25_best.jsonl", "DiGress": "generated_digress_full.jsonl"}
    native_names = {"ELDA": "generated_source_net_v61_best7epoch_topology_safe.jsonl",
                    "FrequencySampler": "d2_policy_field_frequency_native_decoded_view.jsonl"}
    raw_candidates = {name: [r for r in rows(RAW / filename) if not r.get("error")] for name, filename in raw_names.items()}
    native_candidates = {name: [r for r in rows(CACHE2 / filename) if not r.get("error")] for name, filename in native_names.items()}
    ledgers, strict, native_ids = {}, {}, {}
    for name in ("ELDA", "FrequencySampler", "ELDA_Syntax", "ELDA_Unconstrained"):
        with (HF / "attempts" / name / "attempts.csv").open() as handle:
            ledger = list(csv.DictReader(handle))
        # Convert the explicit frozen ledger booleans before applying completeness.
        for r in ledger:
            for k, v in list(r.items()):
                if v in ("True", "False"):
                    r[k] = v == "True"
            for k in ("source_budget_violation", "same_cell_same_net_reuse"):
                r[k] = int(r[k] or 0)
        native_ids[name] = {int(r["attempt"]) for r in ledger if complete(r)}
        strict[name] = sum(r["yosys_valid"] for r in ledger)
        ledgers[name] = ledger
        if name in native_candidates:
            assert {int(Path(r["path"]).parent.name.split("_")[-1]) for r in native_candidates[name]} == native_ids[name]
        else:
            target = OUT / f"{name}_native_features.jsonl"
            if not target.exists():
                with ProcessPoolExecutor(max_workers=8) as executor:
                    output = list(executor.map(payload_row, [(name, i) for i in sorted(native_ids[name])]))
                target.write_text("".join(json.dumps(r) + "\n" for r in output))
            native_candidates[name] = rows(target)
            assert len(native_candidates[name]) == len(native_ids[name])
    prior = read(NATIVE / "v61_policy_native_graph_metrics.json")
    native_legacy = {name: prior["methods"]["Frequency sampler" if name == "FrequencySampler" else name]["distribution"]["norm_components_W1"] for name in native_candidates}
    audit = list(csv.DictReader((HERE / "audit_components/component_metric_audit.csv").open()))
    raw_legacy = {r["method"]: float(r["frozen_normalization_W1"]) for r in audit}
    sigmas = read(OUT / "calibration.json")
    a = summarize("raw_cell_net", raw_ref, raw_candidates, sigmas["raw_sigma2"], raw_legacy, {})
    b = summarize("native_source_demand", native_ref, native_candidates, sigmas["native_sigma2"], native_legacy, strict)
    old_raw = read(RAW.parent / "unified_dedup11390_reference_metrics.json")
    raw_aliases = {"AutoGraph": "AutoGraph-labeled-llama-s-e20-best", "G2PT": "G2PT-labeled-e25-best", "DiGress": "DiGress-full"}
    for r in a:
        old = next(item for item in old_raw["metrics"] if item["method"] == raw_aliases[r["method"]])
        r.update(fanout_TV=old["fanout_TV"], fanout_semantics="incidence proxy; no explicit pin assignments",
                 previous_method_specific_degree_MMD2=old["degree_MMD"])
    for r in b:
        old = prior["methods"]["Frequency sampler" if r["method"] == "FrequencySampler" else r["method"]]["distribution"]
        r.update(fanout_TV=old["fanout_TV"], fanout_semantics="exact source-kind/internal-demand-fanout distribution",
                 previous_method_specific_degree_MMD2=old["degree_MMD"])
    for name, table in (("raw_graph_panel", a), ("native_object_panel", b)):
        write_csv(OUT / f"{name}.csv", table)
        fanout_label = "Incidence-proxy TV" if name == "raw_graph_panel" else "Exact demand-fanout TV"
        lines = [f"| Method | Distribution n / 1024 | Fixed-kernel degree MMD² | Ref-mean component-count W1 | W1(C/N) | LCC-ratio W1 | {fanout_label} |", "|---|---:|---:|---:|---:|---:|---:|"]
        for r in table:
            lines.append(f"| {r['method']} | {r['distribution_n']} / 1024 | {r['degree_MMD2_fixed_train_sigma']:.6f} | {r['refmean_component_count_W1']:.6f} | {r['component_fraction_C_over_N_W1']:.6f} | {r['lcc_ratio_W1']:.6f} | {r['fanout_TV']:.6f} |")
        (OUT / f"{name}.md").write_text("\n".join(lines) + "\n")
    sources = [raw_ref_path, native_ref_path, *[RAW / f for f in raw_names.values()], *[CACHE2 / f for f in native_names.values()], NATIVE / "v61_policy_native_graph_metrics.json"]
    write(OUT / "corrected_metrics.json", {"protocol": read(OUT / "frozen_protocol.json"), "calibration": sigmas,
          "raw_graph_panel": a, "native_object_panel": b,
          "cross_panel_ranking_permitted": False, "same_reference_object_ids_verified": True,
          "legacy_component_values_reproduced_all_methods": True,
          "scope": "Feature-cache arithmetic recomputation with ledger-verified native populations; not a fresh independent tool validation of every archived candidate",
          "source_sha256": {str(p): sha(p) for p in sources}, "implementation_sha256": sha(Path(__file__))})


if __name__ == "__main__":
    run()
