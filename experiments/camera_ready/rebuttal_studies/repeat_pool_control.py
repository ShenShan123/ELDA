"""Fixed exploratory repeat of the 39-component control, retaining every run.

No generator execution, test-dependent pool selection, or baseline modification.
The existing pool is included; four new pool draws use the same recipe seed.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl

ROOT = HERE / "run_20261025"
OUT = ROOT / "matched_pool39_repeats"
POOL_SEEDS = (20261025, 20261026, 20261027, 20261028, 20261029)


def pool_dir(seed):
    return ROOT / "matched_pool39" if seed == POOL_SEEDS[0] else OUT / f"pool_{seed}"


def prepare():
    OUT.mkdir(exist_ok=True)
    path = OUT / "frozen_protocol.json"
    protocol = {
        "exploratory_after_primary_and_single_pool_results": True,
        "purpose": "Estimate sensitivity to random component-subset selection at a fixed pool size; no best-pool selection",
        "pool_seeds": list(POOL_SEEDS), "recipe_seed_fixed_across_pools": 20261025,
        "existing_pool_included": 20261025, "new_pool_seeds": list(POOL_SEEDS[1:]),
        "available_parent_pool": "103 ELDA component files used in the primary augmentation; fixed without downstream labels",
        "component_cap": 39, "augmentation_count_each": 256,
        "real_budgets": [64, 256], "predictor_seeds": [0, 1, 2],
        "new_GNN_fits": 24, "existing_GNN_fits": 6,
        "training": "Unchanged primary predictor, 5000 updates, validation-only checkpoint selection",
        "controls": ["real_only", "frequency_stitch", "real_stitch", "extra_real"],
        "control_policy": "Reuse all original control predictions; fixed Frequency pool and recipes; no retraining or weakening",
        "reporting": "All 5 pools x 2 budgets x 3 seeds; pool means and seed details; no winner-only reporting",
        "inference": "Family-only bootstrap conditions on all pools and seeds; pool-plus-family bootstrap conditions on the finite parent pool, fixed Frequency pool, and 3 predictor seeds. Both are exploratory, unadjusted intervals, not generator-population uncertainty.",
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (
            ROOT / "dataset/dataset.jsonl", ROOT / "dataset/frozen_protocol.json",
            ROOT / "training/test_predictions.csv", ROOT / "matched_pool39/pending_predictions.json")},
        "implementation_sha256": {name: sha(HERE / name) for name in (
            "matched_pool_control.py", "repeat_pool_control.py", "train_downstream.py", "build_downstream.py")},
    }
    if path.exists():
        old = read(path)
        assert {k: v for k, v in old.items() if k != "created_utc"} == protocol, "Frozen protocol/input changed"
    else:
        protocol["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write(path, protocol)
    return read(path)


def run_one(seed):
    destination = pool_dir(seed)
    destination.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    for action, marker in (("build", "dataset.jsonl"), ("fit", "pending_predictions.json")):
        if (destination / marker).exists():
            continue
        command = [sys.executable, str(HERE / "matched_pool_control.py"), action,
                   "--out", str(destination), "--pool-seed", str(seed)]
        with (destination / f"{action}.log").open("w") as handle:
            completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
        if completed.returncode:
            raise RuntimeError(f"Pool {seed}, {action} failed; see {destination / (action + '.log')}")
        print(json.dumps({"pool_seed": seed, "completed": action}), flush=True)
    records = read(destination / "pending_predictions.json")
    assert {(r["budget"], r["seed"]) for r in records} == {(b, s) for b in (64, 256) for s in (0, 1, 2)}
    assert len(records) == 6
    return seed


def run():
    prepare()
    # Each child fit uses 3 CPU workers with 2 torch threads; at most 12 fits run concurrently.
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(run_one, seed) for seed in POOL_SEEDS[1:]]
        for future in as_completed(futures):
            print(json.dumps({"pool_complete": future.result()}), flush=True)
    print("All 24 additional fits completed; run summarize to inspect test results.", flush=True)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    import numpy as np
    # Preserve the run-time protocol, including the original analysis-script hash.
    # Analysis can be corrected without rewriting the protocol or any fitted model.
    protocol = read(OUT / "frozen_protocol.json")
    for name, expected in protocol["input_sha256"].items():
        assert sha(ROOT / name) == expected, ("frozen input changed", name)
    for name, expected in protocol["implementation_sha256"].items():
        if name != "repeat_pool_control.py":
            assert sha(HERE / name) == expected, ("training/build code changed", name)
    write(OUT / "analysis_provenance.json", {
        "frozen_script_sha256": protocol["implementation_sha256"]["repeat_pool_control.py"],
        "current_script_sha256": sha(Path(__file__)),
        "analysis_correction": "Validate available-component cap, not exact used-component count: structural recipe selection may leave some of the 39 available components unused. All fixed pools/fits retained; actual counts reported. No outcome-based exclusions.",
    })
    test = sorted([r for r in load_jsonl(ROOT / "dataset/dataset.jsonl") if r["split"] == "test"],
                  key=lambda r: r["id"])
    ids = [r["id"] for r in test]
    labels = np.asarray([r["max_arrival_ns"] for r in test]) * 1000
    families = [r["family"] for r in test]
    names = sorted(set(families))
    indices = [np.flatnonzero(np.asarray(families) == name) for name in names]
    counts = np.asarray([len(ix) for ix in indices])
    assert len(ids) == 256 and len(names) == 27
    all_errors, per_seed, per_pool, audits = {}, [], [], []
    for pool_seed in POOL_SEEDS:
        directory = pool_dir(pool_seed)
        pool_protocol, audit = read(directory / "protocol.json"), read(directory / "label_audit.json")
        assert pool_protocol["seed"] == pool_seed
        assert len(pool_protocol["selected"]) == 39
        assert audit["STA_success"] == 256 and 1 <= audit["unique_used_component_files"] <= 39 and audit["unique_graphs"] == 256
        audits.append({"pool_seed": pool_seed, **audit})
        records = read(directory / "pending_predictions.json")
        assert len(records) == 6
        for row in records:
            mapping = dict(zip(row["test_ids"], row["predictions"]))
            assert len(mapping) == len(ids) and set(mapping) == set(ids)
            errors = np.abs(np.asarray([mapping[sid] for sid in ids]) * 1000 - labels)
            key = (pool_seed, row["budget"], row["seed"])
            assert key not in all_errors
            all_errors[key] = errors
            per_seed.append({"pool_seed": pool_seed, "real_budget": row["budget"], "predictor_seed": row["seed"],
                             "MAE_ps": float(errors.mean()), "selected_step": row["metadata"]["selected_step"]})
        for budget in (64, 256):
            a = np.asarray([all_errors[pool_seed, budget, seed].mean() for seed in (0, 1, 2)])
            per_pool.append({"pool_seed": pool_seed, "real_budget": budget,
                             "available_components": 39, "used_components": audit["unique_used_component_files"],
                             "MAE_ps_seed_mean": float(a.mean()), "MAE_ps_seed_SD": float(a.std(ddof=1))})
    with (ROOT / "training/test_predictions.csv").open() as handle:
        prior = list(csv.DictReader(handle))
    rng = np.random.default_rng(20261030)
    family_draws = rng.integers(0, len(names), size=(5000, len(names)))
    pool_draws = rng.integers(0, len(POOL_SEEDS), size=(5000, len(POOL_SEEDS)))
    comparisons, summary = [], []
    for budget in (64, 256):
        a = np.asarray([[all_errors[p, budget, seed] for seed in (0, 1, 2)] for p in POOL_SEEDS])
        pool_means = a.mean((1, 2))
        summary.append({"real_budget": budget, "pools": len(POOL_SEEDS), "predictor_seeds": 3,
                        "mean_MAE_ps": float(a.mean()), "pool_mean_SD_ps": float(pool_means.std(ddof=1)),
                        "minimum_pool_mean_MAE_ps": float(pool_means.min()), "maximum_pool_mean_MAE_ps": float(pool_means.max()),
                        "seed_mean_SD_ps": float(a.mean((0, 2)).std(ddof=1))})
        for control in protocol["controls"]:
            mapping = {(int(r["seed"]), r["id"]): r for r in prior if r["model"] == "PinGNN"
                       and r["group"] == control and int(r["real_budget"]) == budget}
            assert len(mapping) == 3 * len(ids)
            ce = np.asarray([[abs(float(mapping[s, sid]["prediction_ns"]) - float(mapping[s, sid]["y_ns"])) * 1000
                              for sid in ids] for s in (0, 1, 2)])
            assert all(abs(float(mapping[s, sid]["y_ns"]) * 1000 - labels[i]) < 1e-9
                       for s in (0, 1, 2) for i, sid in enumerate(ids))
            # Negative delta favors ELDA; average per-seed absolute errors, never ensemble predictions.
            delta = a.mean(1) - ce.mean(0)[None, :]
            sums = np.asarray([[d[ix].sum() for ix in indices] for d in delta])
            family_boot = sums.mean(0)[family_draws].sum(1) / counts[family_draws].sum(1)
            joint_boot = np.asarray([sums[pp][:, ff].sum() / (len(pp) * counts[ff].sum())
                                     for pp, ff in zip(pool_draws, family_draws)])
            flo, fhi = np.quantile(family_boot, [.025, .975])
            jlo, jhi = np.quantile(joint_boot, [.025, .975])
            comparisons.append({"real_budget": budget, "control": control,
                "ELDA_MAE_ps": float(a.mean()), "control_MAE_ps": float(ce.mean()),
                "ELDA_minus_control_ps": float(delta.mean()), "MAE_reduction_percent": float(-100 * delta.mean() / ce.mean()),
                "pools_with_lower_mean_MAE": int(np.sum(pool_means < ce.mean())), "pools": len(POOL_SEEDS),
                "family_CI95_low_ps": float(flo), "family_CI95_high_ps": float(fhi),
                "pool_and_family_CI95_low_ps": float(jlo), "pool_and_family_CI95_high_ps": float(jhi)})
    result = {"protocol": protocol, "summary": summary, "per_pool": per_pool, "per_seed": per_seed,
              "comparisons": comparisons, "construction_audits": audits,
              "result_input_sha256": {str(pool_dir(s).relative_to(ROOT)): sha(pool_dir(s) / "pending_predictions.json") for s in POOL_SEEDS}}
    for name, rows in (("summary", summary), ("per_pool", per_pool), ("per_seed", per_seed), ("paired_comparisons", comparisons)):
        write_csv(OUT / f"{name}.csv", rows)
    write(OUT / "results.json", result)
    print(json.dumps({"summary": summary, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "summarize"])
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "summarize": summarize}[args.action]()
