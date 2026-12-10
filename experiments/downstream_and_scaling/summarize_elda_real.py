"""Audit ELDA-minus-real-only differences from existing predictions; no training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", type=Path,
                        default=Path(__file__).parent / "run_20261025/training")
    args = parser.parse_args()
    root = args.training
    sources = [root / name for name in (
        "test_predictions.csv", "downstream_results.csv", "paired_comparisons.csv")]
    predictions = read_csv(sources[0])
    scores = {(int(r["real_budget"]), r["group"], int(r["seed"])): float(r["MAE_ns"]) * 1000
              for r in read_csv(sources[1]) if r["model"] == "PinGNN"}
    previous = {int(r["real_budget"]): r for r in read_csv(sources[2])
                if r["control"] == "real_only"}
    errors, labels, families = {}, {}, {}
    for row in predictions:
        if row["model"] != "PinGNN" or row["group"] not in ("real_only", "elda_stitch"):
            continue
        sid = row["id"]
        key = (int(row["real_budget"]), row["group"], int(row["seed"]), sid)
        assert key not in errors, ("duplicate prediction", key)
        label = float(row["y_ns"])
        assert sid not in labels or labels[sid] == label, ("label mismatch", sid)
        assert sid not in families or families[sid] == row["family"], ("family mismatch", sid)
        labels[sid], families[sid] = label, row["family"]
        errors[key] = abs(float(row["prediction_ns"]) - label) * 1000
    ids = sorted(labels)
    names = sorted(set(families.values()))
    assert len(ids) == 256 and len(names) == 27
    budgets, seeds = (64, 256), (0, 1, 2)
    assert len(errors) == len(budgets) * 2 * len(seeds) * len(ids)
    family_indices = [np.asarray([i for i, sid in enumerate(ids) if families[sid] == name])
                      for name in names]
    counts = np.asarray([len(ix) for ix in family_indices])
    draws = np.random.default_rng(20261025).integers(0, len(names), size=(5000, len(names)))
    rows, seed_summary = [], []
    largest_score_difference_ps = 0.0
    largest_previous_difference_ps = 0.0
    for budget in budgets:
        real = np.asarray([[errors[budget, "real_only", seed, sid] for sid in ids] for seed in seeds])
        elda = np.asarray([[errors[budget, "elda_stitch", seed, sid] for sid in ids] for seed in seeds])
        seed_deltas = elda.mean(1) - real.mean(1)
        seed_summary.append({
            "real_budget": budget,
            "improving_seeds": int(np.sum(seed_deltas < 0)), "total_seeds": len(seeds),
            "paired_seed_delta_mean_ps": float(seed_deltas.mean()),
            "paired_seed_delta_SD_ps": float(seed_deltas.std(ddof=1)),
            "paired_seed_delta_min_ps": float(seed_deltas.min()),
            "paired_seed_delta_max_ps": float(seed_deltas.max()),
        })
        for index, seed in enumerate((*seeds, "mean_over_seeds")):
            a = real[index] if index < len(seeds) else real.mean(0)
            b = elda[index] if index < len(seeds) else elda.mean(0)
            delta = b - a
            sums = np.asarray([delta[ix].sum() for ix in family_indices])
            boot = sums[draws].sum(1) / counts[draws].sum(1)
            low, high = np.quantile(boot, [.025, .975])
            record = {
                "real_budget": budget, "seed": seed,
                "real_only_MAE_ps": float(a.mean()), "ELDA_MAE_ps": float(b.mean()),
                "ELDA_minus_real_only_ps": float(delta.mean()),
                "MAE_reduction_percent": float(-100 * delta.mean() / a.mean()),
                "paired_family_CI95_low_ps": float(low),
                "paired_family_CI95_high_ps": float(high),
                "test_families": len(names), "test_samples": len(ids),
                "bootstrap_replicates": len(draws),
            }
            rows.append(record)
            if index < len(seeds):
                for group, value in (("real_only", a.mean()), ("elda_stitch", b.mean())):
                    discrepancy = abs(float(value) - scores[budget, group, seed])
                    largest_score_difference_ps = max(largest_score_difference_ps, discrepancy)
                    assert discrepancy < 1e-9, (budget, seed, group, discrepancy)
            else:
                old = previous[budget]
                expected = (-1000 * float(old["MAE_reduction_ns"]),
                            -1000 * float(old["paired_family_CI95_high_ns"]),
                            -1000 * float(old["paired_family_CI95_low_ns"]))
                actual = (record["ELDA_minus_real_only_ps"], float(low), float(high))
                discrepancy = max(abs(x - y) for x, y in zip(actual, expected))
                largest_previous_difference_ps = max(largest_previous_difference_ps, discrepancy)
                assert discrepancy < 1e-9, (budget, discrepancy)
    with (root / "elda_minus_real_only.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "difference_definition": "ELDA MAE minus real-only MAE; negative favors ELDA",
        "aggregation": "Mean of per-seed absolute errors, not error of ensemble-averaged predictions",
        "interval": "Percentile paired family-cluster bootstrap, 5000 draws, RNG seed 20261025; sample-weighted MAE",
        "scope": "Intervals condition on the fixed candidate pool and observed predictor seeds; families alone are resampled. Per-seed intervals are descriptive and unadjusted. Three improving seeds do not establish a population-level training-seed guarantee.",
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "validation": {"largest_recomputed_score_difference_ps": largest_score_difference_ps,
                       "largest_previous_pooled_difference_ps": largest_previous_difference_ps,
                       "matched_test_ids_and_labels": True},
        "seed_summary": seed_summary, "comparisons": rows,
    }
    (root / "elda_minus_real_only.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"seed_summary": seed_summary, "comparisons": rows,
                      "validation": report["validation"]}, indent=2))


if __name__ == "__main__":
    main()
