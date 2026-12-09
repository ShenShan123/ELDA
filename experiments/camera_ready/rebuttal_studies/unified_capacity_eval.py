"""Score ELDA-small / ELDA-tiny in the unified final-circuit (cell driver-load) view.

Same 11,390-object reference, training-derived kernel and metric code as
run_20261028_completion_reassessment; full ELDA is recomputed as a parity check.
No generator calls; exported netlists are read as frozen.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import materialized_graph_views as view
from audit_frozen import HERE, sha, w1, write, write_csv
from correct_evaluation_views import degree_vector, kernel_mean, mmd2, rows, train_sigma2

SOURCE = HERE / "run_20261028_completion_reassessment"
OUT = HERE / "run_20261030_unified_capacity"
VIEW = "cell_driver_load"
MODELS = {"ELDA_small": HERE / "run_20261027_p1_capacity_gpu/small/attempts",
          "ELDA_tiny": HERE / "run_20261028_tiny_factorized_search/trials/factorized_lr3e4/attempts"}


def feature(path):
    post = view.extract(view.parse_verilog(path))
    return {"path": str(path), "sha256": sha(path), **post[VIEW]}


def metrics(reference, fs, sigma, xx):
    x = np.stack([degree_vector(f) for f in reference])
    y = np.stack([degree_vector(f) for f in fs])
    refc = [f["component_count"] for f in reference]
    return {"n": len(fs), "degree_MMD2": mmd2(x, y, sigma, xx),
            "refmean_component_W1": w1(refc, [f["component_count"] for f in fs]) / max(float(np.mean(refc)), 1.),
            "component_fraction_W1": w1([f["component_count"] / f["node_count"] for f in reference],
                                        [f["component_count"] / f["node_count"] for f in fs]),
            "LCC_W1": w1([f["lcc_ratio"] for f in reference], [f["lcc_ratio"] for f in fs])}


def main():
    OUT.mkdir(exist_ok=True)
    reference = [r[VIEW] for r in rows(SOURCE / "reference.jsonl")]
    sigma = train_sigma2([r[VIEW] for r in rows(SOURCE / "training.jsonl")])
    x = np.stack([degree_vector(f) for f in reference])
    xx = kernel_mean(x, x, sigma)
    published = {r["method"]: r for r in rows_csv(SOURCE / "post_completion_metrics.csv")
                 if r["view"] == VIEW and r["selection"] == "all_tool_pass"}
    elda = [r["post"][VIEW] for r in rows(SOURCE / "candidates.jsonl")
            if r["method"] == "ELDA" and r["post_available"] and r["all_three_tool_pass"]]
    parity = metrics(reference, elda, sigma, xx)
    assert abs(parity["degree_MMD2"] - float(published["ELDA"]["degree_MMD2"])) < 1e-9, "ELDA parity failed"
    results = [{"method": "ELDA (parity)", **parity}]
    for name, folder in MODELS.items():
        paths = sorted(folder.glob("attempt_*/candidate.verify_only.v"))
        with ProcessPoolExecutor(32) as pool:
            fs = list(pool.map(feature, paths))
        results.append({"method": name, **metrics(reference, fs, sigma, xx)})
    for m in ("AutoGraph", "G2PT", "DiGress"):
        r = published[m]
        results.append({"method": f"{m} (published)", "n": int(r["n"]), **{k: float(r[k]) for k in
                        ("degree_MMD2", "refmean_component_W1", "component_fraction_W1", "LCC_W1")}})
    write_csv(OUT / "summary.csv", results)
    write(OUT / "audit.json", {"view": VIEW, "reference_n": len(reference), "sigma2": sigma,
                               "elda_parity_degree_MMD2": parity["degree_MMD2"],
                               "elda_published_degree_MMD2": float(published["ELDA"]["degree_MMD2"]),
                               "sources": {k: str(v) for k, v in MODELS.items()}})
    print(json.dumps(results, indent=1))


def rows_csv(path):
    import csv
    with open(path) as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    main()
