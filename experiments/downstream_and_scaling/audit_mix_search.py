"""Recompute the full search, same-ratio comparisons, and descriptive test minima."""
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from audit_frozen import HERE, read, sha, write


def csv_rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main():
    root = HERE / "run_20261025"
    out = root / "augmentation_mix_search"
    protocol = read(out / "frozen_protocol.json")
    for name, expected in protocol["source_sha256"].items():
        assert sha(root / name) == expected
    assert sha(HERE / "train_downstream.py") == protocol["training_script_sha256"]
    assert sha(HERE / "search_augmentation_mix.py") == protocol["search_script_sha256"]
    selected = read(out / "validation_selection.json")
    summary, details = csv_rows(out / "summary.csv"), csv_rows(out / "per_seed.csv")
    pred = csv_rows(out / "test_predictions.csv")
    assert len(details) == 36 and len(pred) == 36 * 256
    errors, family, labels = {}, {}, {}
    for row in pred:
        b, g, p, s = int(row["real_budget"]), row["group"], int(row["augmentation_percent"]), int(row["seed"])
        sid, y = row["id"], float(row["y_ns"])
        assert sid not in labels or labels[sid] == y
        assert sid not in family or family[sid] == row["family"]
        labels[sid], family[sid] = y, row["family"]
        key = (b, g, p, s)
        mapping = errors.setdefault(key, {})
        assert sid not in mapping
        mapping[sid] = abs(y - float(row["prediction_ns"])) * 1000
    ids = sorted(labels)
    assert len(ids) == 256 and len(set(family.values())) == 27
    maximum_difference = 0.
    for row in details:
        key = (int(row["real_budget"]), row["group"], int(row["augmentation_percent"]), int(row["seed"]))
        assert set(errors[key]) == set(ids)
        diff = abs(statistics.mean(errors[key].values()) - float(row["MAE_ns"]) * 1000)
        maximum_difference = max(maximum_difference, diff)
        assert diff < 1e-9
    for budget in (64, 256):
        for group in ("elda_stitch", "frequency_stitch"):
            choices = [r for r in summary if int(r["real_budget"]) == budget and r["group"] == group]
            chosen = min(choices, key=lambda r: (float(r["mean_validation_MAE_ps"]), {50: 0, 25: 1, 75: 2}[int(r["augmentation_percent"])]))
            actual = next(r for r in selected["selected"] if r["real_budget"] == budget and r["group"] == group)
            assert int(chosen["augmentation_percent"]) == actual["augmentation_percent"]
    # Every same-ratio contrast in the frozen grid, not just the favorable one.
    families = sorted(set(family.values()))
    indices = [np.asarray([i for i, sid in enumerate(ids) if family[sid] == name]) for name in families]
    counts = np.asarray([len(ix) for ix in indices])
    draws = np.random.default_rng(20261031).integers(0, len(families), size=(5000, len(families)))
    contrasts = []
    for budget in (64, 256):
        for percent in (25, 50, 75):
            elda = np.asarray([[errors[budget, "elda_stitch", percent, seed][sid] for sid in ids] for seed in (0, 1, 2)])
            freq = np.asarray([[errors[budget, "frequency_stitch", percent, seed][sid] for sid in ids] for seed in (0, 1, 2)])
            delta = elda.mean(0) - freq.mean(0)
            sums = np.asarray([delta[ix].sum() for ix in indices])
            boot = sums[draws].sum(1) / counts[draws].sum(1)
            low, high = np.quantile(boot, [.025, .975])
            contrasts.append({"real_budget": budget, "augmentation_percent_both_methods": percent,
                "ELDA_MAE_ps": float(elda.mean()), "Frequency_MAE_ps": float(freq.mean()),
                "ELDA_minus_Frequency_ps": float(delta.mean()), "reduction_percent": float(-100 * delta.mean() / freq.mean()),
                "improving_paired_predictor_seeds": int(np.sum(elda.mean(1) < freq.mean(1))),
                "family_CI95_low_ps": float(low), "family_CI95_high_ps": float(high)})
    with (out / "same_ratio_comparisons.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    cases = {}
    for row in details:
        if row["group"] == "elda_stitch":
            cases.setdefault((int(row["real_budget"]), "primary_pool_aug" + row["augmentation_percent"]), {})[int(row["seed"])] = float(row["MAE_ns"]) * 1000
    for row in csv_rows(root / "matched_pool39_repeats/per_seed.csv"):
        cases.setdefault((int(row["real_budget"]), "capped_pool_" + row["pool_seed"]), {})[int(row["predictor_seed"])] = float(row["MAE_ps"])
    minima = []
    for budget in (64, 256):
        options = []
        for (b, name), values in cases.items():
            if b == budget:
                assert set(values) == {0, 1, 2}
                options.append({"configuration": name, "MAE_ps_mean": statistics.mean(values.values()),
                                "MAE_ps_seed_SD": statistics.stdev(values.values()), "per_seed_MAE_ps": values})
        assert len(options) == 8
        singles = [{"configuration": c["configuration"], "seed": s, "MAE_ps": value}
                   for c in options for s, value in c["per_seed_MAE_ps"].items()]
        minima.append({"real_budget": budget, "configurations_examined": len(options),
                       "best_observed_three_seed_mean": min(options, key=lambda r: r["MAE_ps_mean"]),
                       "best_observed_individual_run": min(singles, key=lambda r: r["MAE_ps"]),
                       "all_ELDA_configurations": options})
    write(out / "observed_best.json", {"scope": "Descriptive test-oracle minima over all 8 observed ELDA configurations per budget; not unbiased expected performance or a theoretical ceiling", "budgets": minima})
    proof = {"all_36_runs_and_9216_predictions_recomputed": True,
             "maximum_MAE_difference_ps": maximum_difference,
             "selections_match_validation_minima": True,
             "original_sources_and_training_code_hashes_unchanged": True,
             "search_script_matches_frozen_hash": True,
             "validation_selection_file_precedes_test_predictions": (out / "validation_selection.json").stat().st_mtime < (out / "test_predictions.csv").stat().st_mtime,
             "all_six_same_ratio_contrasts_retained": True,
             "analysis_script_sha256": sha(Path(__file__))}
    assert proof["validation_selection_file_precedes_test_predictions"]
    write(out / "integrity_checks.json", proof)
    print(json.dumps({"integrity": proof, "same_ratio_contrasts": contrasts,
                      "observed_minima": [{k: v for k, v in r.items() if k != "all_ELDA_configurations"} for r in minima]}, indent=2))


if __name__ == "__main__":
    main()
