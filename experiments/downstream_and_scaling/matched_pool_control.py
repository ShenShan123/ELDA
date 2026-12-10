"""Exploratory, label-blind cap of ELDA's component pool to Frequency's 39.

Added after the primary experiment revealed differing numbers of component files.
All seeds/budgets are retained; this does not replace the primary experiment.
"""
import argparse
import csv
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl, load_specs, stitch_graph, budget_recipe, label_job
from stitch_sta_pilot import library_cells, read_module, LIBERTY


ROOT = HERE / "run_20261025"
OUT = ROOT / "matched_pool39"
POOL_SEED = 20261025


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "dataset.jsonl").exists():
        raise FileExistsError(f"Preserve existing dataset: {OUT}")
    protocol = read(ROOT / "dataset/frozen_protocol.json")
    rows = load_jsonl(ROOT / "dataset/dataset.jsonl")
    forbidden = {r["graph"]["structure_fingerprint"] for r in rows if r["split"] in {"val", "test"}}
    # Parent pool is the already-used, size-feasible ELDA pool, selected without
    # downstream scores. Cap the number of available components at 39.
    used_paths = {}
    for row in rows:
        if row["source"] == "elda_stitch":
            for component in read(row["recipe"])["components"]:
                used_paths[component["path"]] = component
    entries = [used_paths[path] for path in sorted(used_paths)]
    selected = random.Random(POOL_SEED).sample(entries, 39)
    write(OUT / "protocol.json", {"exploratory_after_primary": True, "reason": "Control distinct-component pool size, not select on test effects",
          "seed": POOL_SEED, "recipe_seed": 20261025, "available_components": 39, "selected": selected, "augmentation": protocol["augmentation"],
          "primary_dataset_sha256": sha(ROOT / "dataset/dataset.jsonl")})
    specs = load_specs()
    known, sequential = library_cells(LIBERTY)
    pool = []
    for entry in selected:
        module = read_module(entry["path"], known, sequential)
        module["provenance"] = entry
        pool.append(module)
    rng, used, jobs = random.Random(20261025), set(), []
    seen_graphs = set()
    attempts = 0
    while len(jobs) < 256:
        modules, trials = budget_recipe(pool, rng, protocol["augmentation"], used)
        folder = OUT / f"assembly_{attempts:04d}"
        folder.mkdir(exist_ok=True)
        graph, recipe = stitch_graph(modules, folder / "design.v", specs, rng, protocol["augmentation"]["bridge_cap"])
        attempts += 1
        if graph["structure_fingerprint"] in forbidden | seen_graphs:
            continue
        seen_graphs.add(graph["structure_fingerprint"])
        write(folder / "recipe.json", recipe)
        jobs.append({"id": f"elda_pool39_{attempts-1:04d}", "source": "elda_stitch_pool39", "split": "augmentation", "family": None,
                     "family_sources": [], "netlist": str((folder / "design.v").resolve()), "recipe": str(folder / "recipe.json"), "graph": graph})
    labeled = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(label_job, row) for row in jobs]
        for future in as_completed(futures):
            labeled.append(future.result())
    assert len(labeled) == 256 and all(r["status"] == "ok" for r in labeled)
    labeled.sort(key=lambda r: r["id"])
    (OUT / "dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labeled))
    component_counts = Counter(c["sha256"] for r in labeled for c in read(r["recipe"])["components"])
    write(OUT / "label_audit.json", {"attempts": attempts, "STA_success": len(labeled), "unique_used_component_files": len(component_counts),
          "unique_graphs": len(seen_graphs), "cells_min": min(r["graph"]["globals"][0] for r in labeled), "cells_max": max(r["graph"]["globals"][0] for r in labeled)})
    print(json.dumps({"pool39_labeled": len(labeled), "used_components": len(component_counts)}), flush=True)


def fit_job(budget, seed):
    import torch
    from train_downstream import tensors_from_rows, fit_gnn, predict, metrics
    torch.set_num_threads(2)
    main, cells, pins = tensors_from_rows(load_jsonl(ROOT / "dataset/dataset.jsonl"), load_specs())
    aug, _, _ = tensors_from_rows(load_jsonl(OUT / "dataset.jsonl"), load_specs())
    real = sorted([r for r in main if r["split"] == "train"], key=lambda r: r["id"])
    val, test = [r for r in main if r["split"] == "val"], [r for r in main if r["split"] == "test"]
    config = read(ROOT / "dataset/frozen_protocol.json")["predictor"]
    model, scalers, ym, ys, meta = fit_gnn(real[:budget], aug, val, config, len(cells), len(pins), seed, OUT / f"R{budget}_seed{seed}.pt")
    pred = predict(model, test, scalers, ym, ys)
    return {"budget": budget, "seed": seed, "predictions": pred.tolist(), "test_ids": [r["id"] for r in test], "metadata": meta}


def fit():
    records = []
    with ProcessPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fit_job, b, s) for b in (64, 256) for s in (0, 1, 2)]
        for future in as_completed(futures):
            result = future.result()
            records.append(result)
            print(json.dumps({"budget": result["budget"], "seed": result["seed"], **result["metadata"]}), flush=True)
    write(OUT / "pending_predictions.json", records)


def summarize():
    import numpy as np
    from train_downstream import metrics
    records = read(OUT / "pending_predictions.json")
    primary = load_jsonl(ROOT / "dataset/dataset.jsonl")
    test = [r for r in primary if r["split"] == "test"]
    y, families = np.asarray([r["max_arrival_ns"] for r in test]), [r["family"] for r in test]
    details, summary, comparisons = [], [], []
    prior = list(csv.DictReader((ROOT / "training/test_predictions.csv").open()))
    fams = sorted(set(families))
    indices = [np.flatnonzero(np.asarray(families) == f) for f in fams]
    draw = np.random.default_rng(20261025).integers(0, len(fams), (5000, len(fams)))
    for budget in (64, 256):
        ours = []
        for row in sorted([r for r in records if r["budget"] == budget], key=lambda r: r["seed"]):
            assert row["test_ids"] == [r["id"] for r in test]
            pred = np.asarray(row["predictions"])
            details.append({"budget": budget, "seed": row["seed"], **metrics(y, pred, families), **row["metadata"]})
            ours.append(np.abs(y - pred))
        a = np.asarray(ours)
        summary.append({"budget": budget, "MAE_ns_mean": float(a.mean()), "MAE_ns_seed_std": float(a.mean(1).std(ddof=1))})
        oe = a.mean(0)
        for control in ("real_only", "frequency_stitch", "real_stitch", "extra_real"):
            crows = [r for r in prior if int(r["real_budget"]) == budget and r["group"] == control and r["model"] == "PinGNN"]
            by_id = {}
            for r in crows:
                by_id.setdefault(r["id"], []).append(abs(float(r["prediction_ns"]) - float(r["y_ns"])))
            ce = np.asarray([np.mean(by_id[r["id"]]) for r in test])
            delta = ce - oe
            sums, counts = np.asarray([delta[ix].sum() for ix in indices]), np.asarray([len(ix) for ix in indices])
            boot = sums[draw].sum(1) / counts[draw].sum(1)
            lo, hi = np.quantile(boot, [.025, .975])
            comparisons.append({"budget": budget, "control": control, "ELDA_pool39_MAE_ns": float(oe.mean()), "control_MAE_ns": float(ce.mean()),
                  "reduction_percent": float(100 * delta.mean() / ce.mean()), "reduction_ns": float(delta.mean()), "CI95_low_ns": float(lo), "CI95_high_ns": float(hi)})
    write(OUT / "results.json", {"exploratory": True, "summary": summary, "per_seed": details, "paired_comparisons": comparisons})
    for filename, rows in (("summary.csv", summary), ("per_seed_results.csv", details), ("paired_comparisons.csv", comparisons)):
        with (OUT / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sorted({k for row in rows for k in row}))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"summary": summary, "paired": comparisons}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["build", "fit", "summarize"])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--pool-seed", type=int, default=POOL_SEED)
    args = p.parse_args()
    OUT, POOL_SEED = args.out.resolve(), args.pool_seed
    {"build": build, "fit": fit, "summarize": summarize}[args.action]()
