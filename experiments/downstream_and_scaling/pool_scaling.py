"""Generated-pool scaling: downstream error vs. number of ELDA circuits available for augmentation.

Nested random subsets (fixed seed) of the 189 eligible combinational ELDA circuits, 64 real
training circuits, and the mixing ratio that validation selected for the full pool in the
original unstitched / pin-level studies (frozen here, not re-selected). Fit loop, numerics,
seeds and test set are those of data_efficiency.py. No generator calls.
"""
from __future__ import annotations

import argparse
import datetime
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

import data_efficiency as de
from audit_frozen import HERE, read, sha, write, write_csv

OUT = HERE / "run_20261102_pool_scaling"
POOL_SIZES = (24, 47, 95, 189)
SEEDS = (0, 1, 2)
SUBSET_SEED = 20261102


def frozen_counts():
    """Augmentation-per-batch chosen on validation for the full ELDA pool at 64 real circuits."""
    counts = {}
    for row in read(HERE / "run_20261030_unstitched/validation_selection.json")["selected"]:
        if row["group"] == "elda_single" and row["task"] in de.TASKS:
            counts[row["task"]] = row["augmentation_per_batch"]
    for row in read(HERE / "run_20261030_pin_timing/validation_selection.json")["selected"]:
        if row["group"] == "elda_single":
            counts["node_arrival_ps"] = row["augmentation_per_batch"]
    assert set(counts) == set(de.TASKS), counts
    return counts


def freeze():
    OUT.mkdir(exist_ok=True)
    protocol = {
        "name": "ELDA generated-pool scaling study", "client_date": "2026-11-02", "exploratory": True,
        "prior_observation": "Full-pool (189) outcomes at 64 real circuits observed; no subset outcomes observed at freeze.",
        "pool_sizes": list(POOL_SIZES), "subset": f"nested prefixes of id-sorted pool shuffled with seed {SUBSET_SEED}",
        "augmentation_per_batch": frozen_counts(), "real_budget": 64, "seeds": list(SEEDS), "tasks": list(de.TASKS),
        "predictor": read(de.GRAPH_SOURCE / "frozen_protocol.json")["predictor"],
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == protocol, "Frozen protocol mismatch"
    else:
        write(target, {**protocol, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})


def patched_data(task, budget):
    cells, pins, base, val, test, groups = ORIGINAL_DATA(task, budget)
    pool = sorted(groups["elda_single"], key=lambda r: r["id"])
    assert len(pool) == 189
    random.Random(SUBSET_SEED).shuffle(pool)
    for n in POOL_SIZES:
        groups[f"elda_pool{n}"] = pool[:n]
    return cells, pins, base, val, test, groups


ORIGINAL_DATA = de.data


def fit_job(task, size, count, seed):
    de.OUT, de.data = OUT, patched_data
    return de.fit_job(task, 64, f"elda_pool{size}", count, seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    freeze()
    counts = read(OUT / "frozen_protocol.json")["augmentation_per_batch"]
    jobs = [(t, n, counts[t], s) for t in de.TASKS for n in POOL_SIZES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [f.result() for f in as_completed([pool.submit(fit_job, *j) for j in jobs])]
    import numpy as np
    import torch
    from train_downstream import predict as graph_predict
    de.OUT, de.data = OUT, patched_data
    config = read(OUT / "frozen_protocol.json")["predictor"]
    per_seed, summary = [], []
    for task in de.TASKS:
        pin = task == "node_arrival_ps"
        cells, pins, _, _, test, _ = patched_data(task, 64)
        ty, tm = de.targets(test, pin)
        y = ty[tm].numpy() if pin else np.asarray([r["y"] for r in test])
        for n in POOL_SIZES:
            maes = []
            for seed in SEEDS:
                obj = torch.load(OUT / "training" / task / f"R64_elda_pool{n}_aug{counts[task]}_seed{seed}.pt",
                                 map_location="cpu", weights_only=False)
                model = de.model_for(task, len(cells), len(pins), config)
                model.load_state_dict(obj["model"])
                pred = (de.predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])[tm].numpy() if pin
                        else graph_predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"]))
                maes.append(float(np.abs(pred - y).mean()))
                per_seed.append({"task": task, "pool_size": n, "seed": seed, "MAE": maes[-1]})
            summary.append({"task": task, "pool_size": n, "augmentation_percent": counts[task] * 100 / 16,
                            "MAE_mean": float(np.mean(maes)), "MAE_seed_SD": float(np.std(maes, ddof=1))})
    write_csv(OUT / "per_seed.csv", per_seed)
    write_csv(OUT / "summary.csv", summary)
    write(OUT / "STATUS.json", {"stage": "complete", "fits": len(records)})


if __name__ == "__main__":
    main()
