"""Unified native and common cell-projection evaluation, fixed before sampling."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import elda_p1_capacity as run
from audit_frozen import HERE, HF, complete, read, sha, w1, write, write_csv
from correct_evaluation_views import NATIVE, RAW, degree_vector, kernel_mean, train_sigma2
from evaluate_gru_pilot import feature_summary
from gru_extended_marginals import functions

OUT = run.ROOT / "evaluation"
READ_GRAPH_HASHES = {}


@lru_cache(maxsize=1)
def legacy():
    return functions()


def project(feature):
    """Undirected clique projection of typed incidence, with no pin inference."""
    fns = legacy()
    labels = feature["labels"]
    assert labels is not None and len(labels) == feature["node_count"]
    cells = [i for i, label in enumerate(labels) if 0 <= label < 139]
    new = {old: i for i, old in enumerate(cells)}
    adjacency = [set() for _ in labels]
    out = [set() for _ in cells]
    for a, b in feature["edges"]:
        adjacency[a].add(b); adjacency[b].add(a)
        if a in new and b in new:
            out[new[a]].add(new[b]); out[new[b]].add(new[a])
    for i, neighbors in enumerate(adjacency):
        if i in new: continue
        ns = [new[j] for j in neighbors if j in new]
        for a in ns:
            out[a].update(b for b in ns if b != a)
    ls = [labels[i] for i in cells]
    c, lcc = fns["components"](out)
    edges = [[i, j] for i, ns in enumerate(out) for j in sorted(ns) if i < j]
    n = len(cells)
    return {"node_count": n, "labels": ls, "edges": edges, "edge_count": len(edges),
        "degrees": list(map(len, out)), "component_count": c, "lcc_ratio": lcc,
        "edge_density": 2 * len(edges) / (n * (n - 1)) if n > 1 else 0.,
        "h_a2": fns["h_a2"](ls, out)}


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def feature_with_edges(row):
    """Archived raw profiles omit adjacency; load their pinned original graph."""
    if "edges" in row["feature"]:
        return row["feature"]
    path = Path(row["path"])
    raw = path.read_bytes()
    READ_GRAPH_HASHES[str(path)] = __import__("hashlib").sha256(raw).hexdigest()
    if path.suffix == ".pt":
        import io
        graph = torch.load(io.BytesIO(raw), weights_only=False, map_location="cpu")
        f = legacy()["graph_feature_payload"](graph)
    else:
        obj = json.loads(raw)
        labels = obj["node_types"]
        n = len(obj["nodes"])
        assert labels == row["feature"]["labels"] and len(labels) == n
        edges = set()
        for e in obj["edges"]:
            if isinstance(e, dict):
                a = e.get("source", e.get("src", e.get("u")))
                b = e.get("target", e.get("dst", e.get("v")))
            else: a, b = e[:2]
            a, b = int(a), int(b)
            if 0 <= a < n and 0 <= b < n and a != b: edges.add((min(a,b), max(a,b)))
        f = {**row["feature"], "edges": sorted(edges)}
        assert len(edges) == row["feature"]["edge_count"]
    assert f["node_count"] == row["feature"]["node_count"]
    assert f["labels"] == row["feature"]["labels"]
    assert f["degrees"] == row["feature"]["degrees"]
    return f


def calibrate():
    run.check()
    path = OUT / "common_projection_calibration.json"
    if path.exists(): return
    names = set(read(HERE / "run_20261025/evaluation_corrections/frozen_protocol.json")["training_objects"])
    selected = []
    with (RAW / "train_source_clean_graph_profiles.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["path"] in names:
                assert not row.get("error")
                selected.append({"path": row["path"], "feature": project(feature_with_edges(row))})
    assert len(selected) == 256 and len({r["path"] for r in selected}) == 256
    write(path, {"created_utc": run.stamp(), "sigma2": train_sigma2([r["feature"] for r in selected]),
        "n": 256, "training_paths": [r["path"] for r in selected], "source_sha256": sha(RAW / "train_source_clean_graph_profiles.jsonl"),
        "definition": "Cell-only undirected clique projection; same view/kernel for all methods; no generated calibration data",
        "raw_graph_sources_sha256": READ_GRAPH_HASHES,
        "protocol_sha256": sha(run.ROOT / "frozen_protocol.json")})
    write(OUT / "projection_training_features.json", selected)


def sample_worker(index):
    subprocess.run([sys.executable, str(Path(run.__file__)), "sample_one", "--index", str(index)], check=True,
        stdout=subprocess.DEVNULL)
    return read(run.SMALL / f"attempts/attempt_{index:04d}/report.json")


def sample():
    run.check()
    selected = read(run.SMALL / "training_complete.json")
    marker = run.SMALL / "model_selected_before_generation.json"
    if not marker.exists():
        write(marker, {"created_utc": run.stamp(), **selected,
            "projection_calibration_sha256": sha(OUT / "common_projection_calibration.json")})
    assert sha(run.SMALL / "best.pt") == read(marker)["checkpoint_sha256"]
    indices = [i for i in range(256) if not (run.SMALL / f"attempts/attempt_{i:04d}/report.json").exists()]
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn")) as pool:
        fs = [pool.submit(sample_worker, i) for i in indices]
        for n, future in enumerate(as_completed(fs), 256 - len(indices) + 1):
            r = future.result()
            run.status(run.SMALL, "sampling", completed=n, planned=256)
            print({"completed": n, "attempt": r["attempt"], "native": complete(r), "yosys": r["yosys_valid"]}, flush=True)
    write(run.SMALL / "all_attempts.json", [read(run.SMALL / f"attempts/attempt_{i:04d}/report.json") for i in range(256)])
    run.status(run.SMALL, "sampling_complete", attempts=256)


def add_metrics(fs, reference, histograms=None, reference_hist=None):
    fns = legacy()
    if not fs:
        return {k: None for k in ("node_count_W1", "edge_count_W1", "density_W1", "hA2_mean_ratio_target1", "histogram_TV")}
    hs = [r["h_a2"] for r in fs if r["h_a2"] is not None]
    hrs = [r["h_a2"] for r in reference if r["h_a2"] is not None]
    return {"node_count_W1": w1([r["node_count"] for r in reference], [r["node_count"] for r in fs]),
        "edge_count_W1": w1([r["edge_count"] for r in reference], [r["edge_count"] for r in fs]),
        "density_W1": w1([r["edge_density"] for r in reference], [r["edge_density"] for r in fs]),
        "hA2_mean_ratio_target1": float(np.mean(hs) / np.mean(hrs)) if hs and hrs and np.mean(hrs) else None,
        "histogram_TV": fns["tv"](reference_hist, sum(histograms, Counter())) if histograms is not None else None}


def cell_hist(feature):
    fns = legacy()
    return Counter((str(label), fns["fanout_bin"](degree)) for label, degree in zip(feature["labels"], feature["degrees"]))


def evaluate():
    run.check()
    fns = legacy()
    pilot = run.pilot
    pilot.runtime()
    refs = rows(NATIVE / "native_v61_reference_rows_dedup11390.jsonl")
    native_ref = [r["feature"] for r in refs]
    ref_hist = Counter()
    for r in refs: ref_hist.update({tuple(k.split("|", 1)): v for k, v in r["fanout_hist"].items()})
    rawref = rows(RAW / "reference_dedup11392.jsonl")
    assert len(rawref) == len(refs) == 11390
    assert {r["path"] for r in rawref} == {r["path"] for r in refs}
    cell_ref = [project(feature_with_edges(r)) for r in rawref]
    chist = sum((cell_hist(r) for r in cell_ref), Counter())
    methods = {"ELDA": HF / "attempts/ELDA", "ELDA_small": run.SMALL, "FrequencySampler": HF / "attempts/FrequencySampler"}
    native, hist, details = {}, {}, []
    for name, base in methods.items():
        native[name], hist[name] = [], []
        for i in range(256):
            d = base / f"attempts/attempt_{i:04d}"
            r = read(d / "report.json")
            details.append({"method": name, "attempt": i, "native_complete": complete(r),
                "strict_yosys": bool(r.get("strict_pass") and r.get("yosys_valid")),
                "sequence_length": r.get("sequence_length"), "failure_stage": r.get("failure_stage", "")})
            if not complete(r): continue
            graph = torch.load(d / "decoded_graph.pt", weights_only=False, map_location="cpu")
            native[name].append(fns["graph_feature_payload"](graph))
            hist[name].append(fns["source_load_hist"](read(d / "payload.json")))
    g2all = rows(RAW / "generated_g2pt_labeled_e25_best.jsonl")[:256]
    g2 = [project(feature_with_edges(r)) for r in g2all if not r.get("error")]
    projections = {k: [project(f) for f in v] for k, v in native.items() if k != "FrequencySampler"}
    projections["G2PT"] = g2
    summaries = []
    for view, candidates, reference, sigma2, hs, rh in (
        ("native_SD", native, native_ref, read(HERE / "run_20261025/evaluation_corrections/calibration.json")["native_sigma2"], hist, ref_hist),
        ("common_cell_projection", projections, cell_ref, read(OUT / "common_projection_calibration.json")["sigma2"],
            {k: [cell_hist(f) for f in fs] for k, fs in projections.items()}, chist)):
        x = np.stack([degree_vector(f) for f in reference]); kxx = kernel_mean(x, x, sigma2)
        common = min(map(len, candidates.values()))
        for name, fs in candidates.items():
            for pop, n in (("all_complete", len(fs)), ("equal_complete_n", common)):
                part = fs[:n]
                row = {"view": view, "method": name, "population": pop, "attempts": 256,
                    "native_or_graph_parse_complete": len(fs), "sigma2": sigma2,
                    "histogram_meaning": "exact_source_kind_demand_fanout" if view == "native_SD" else "cell_type_undirected_degree_proxy",
                    **feature_summary(part, reference, sigma2, x, kxx),
                    **add_metrics(part, reference, hs[name][:n], rh)}
                summaries.append(row)
    write_csv(OUT / "all_metrics.csv", summaries)
    write(OUT / "evaluation_graph_sources_sha256.json", READ_GRAPH_HASHES)
    write_csv(OUT / "attempt_comparison.csv", details)
    write(OUT / "results.json", {"rows": summaries, "training": read(run.SMALL / "training_complete.json"),
        "G2PT_first256_parse_complete": len(g2), "reference_objects": len(refs),
        "scope": "One small-model seed, unequal training exposure; common projection cannot establish endpoint/functional equivalence"})
    run.status(run.SMALL, "evaluation_complete", attempts=256)


def audit():
    p = run.check()
    tok, _ = run.pilot.runtime()
    cache = torch.load(run.SMALL / "tokens.pt", weights_only=False, map_location="cpu")
    tc = read(run.SMALL / "training_complete.json")
    trace = read(run.SMALL / "training_trace.json")
    best = min(trace, key=lambda r: r["validation_NLL"])
    assert tc["selected_step"] == best["step"] and tc["selected_validation_NLL"] == best["validation_NLL"]
    assert tc["terminal_targets_seen"] == sum(len(s)-1 for s in cache["train"][:tc["terminal_step"]*8])
    assert tc["selected_targets_seen"] == sum(len(s)-1 for s in cache["train"][:tc["selected_step"]*8])
    assert tc["checkpoint_sha256"] == sha(run.SMALL / "best.pt")
    marker = run.SMALL / "model_selected_before_generation.json"
    assert marker.stat().st_mtime_ns > (OUT / "common_projection_calibration.json").stat().st_mtime_ns
    assert all(sha(f) == h for f, h in read(OUT / "evaluation_graph_sources_sha256.json").items())
    assert all(sha(f) == h for f, h in read(OUT / "common_projection_calibration.json")["raw_graph_sources_sha256"].items())
    for i in range(256):
        d = run.SMALL / f"attempts/attempt_{i:04d}"
        r = read(d / "report.json")
        s = torch.load(d / "tokens.pt", weights_only=True)
        assert r["seed"] == 20260629 + i and len(s) == r["sequence_length"] <= 24576
        assert marker.stat().st_mtime_ns < (d / "report.json").stat().st_mtime_ns
        assert complete(tok.audit_tokens(s)) == complete(r)
        if r["yosys_valid"]:
            assert r["strict_pass"] and not r["structural"]["hard_failure"]
    write(OUT / "audit.json", {"passed": True, "training_exposure_reconstructed": True,
        "validation_selection_verified": True, "all256_attempt_denominators_retained": True,
        "source_hashes_unchanged": True, "no_GPU_claim": True})


def pipeline():
    for action in ("prepare", "train"):
        subprocess.run([sys.executable, str(Path(run.__file__)), action], check=True)
    for action in ("sample", "evaluate", "audit"):
        globals()[action]()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("calibrate", "sample", "evaluate", "audit", "pipeline"))
    args = p.parse_args()
    globals()[args.action]()
