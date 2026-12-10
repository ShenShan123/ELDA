"""Independent prediction, selection and bootstrap checks for power mixtures."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "run_20261027_power"
OUT = ROOT / "mixture_search"


def read(name):
    return json.loads((OUT / name).read_text())


def rows(name, root=OUT):
    with (root / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    protocol, selection = read("frozen_protocol.json"), read("validation_selection.json")
    for path, value in protocol["source_sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == value
    choices = {}
    for group in protocol["groups"]:
        for model in ("PinGNN", "SimpleRidge", "CellCountRidge"):
            subset = [r for r in selection["grid"] if r["group"] == group and r["model"] == model]
            assert {r["augmentation_per_batch"] for r in subset} == {2, 4, 8, 12}
            choice = min(subset, key=lambda r: (r["validation_MAE_uW"], {8: 0, 4: 1, 2: 2, 12: 3}[r["augmentation_per_batch"]]))
            assert choice == next(r for r in selection["selected"] if r["group"] == group and r["model"] == model)
            choices[group, model] = choice["augmentation_per_batch"]
    prediction_rows = rows("test_predictions.csv")
    errors = defaultdict(dict)
    families, targets = {}, {}
    for r in prediction_rows:
        key = (r["group"], r["model"], int(r["augmentation_per_batch"]), int(r["seed"]))
        assert r["id"] not in errors[key]
        errors[key][r["id"]] = abs(float(r["prediction_uW"]) - float(r["y_uW"]))
        families[r["id"]] = r["family"]
        if r["id"] in targets:
            assert targets[r["id"]] == float(r["y_uW"])
        targets[r["id"]] = float(r["y_uW"])
    ids = sorted(targets)
    assert len(ids) == 256 and len(set(families.values())) == 27 and len(errors) == 60
    assert len(prediction_rows) == 15360
    assert sum(key[1] == "PinGNN" for key in errors) == 36
    assert all(set(e) == set(ids) for e in errors.values())
    maes = {k: statistics.mean(v.values()) for k, v in errors.items()}
    max_difference = 0.
    for r in rows("per_seed.csv"):
        key = (r["group"], r["model"], int(r["augmentation_per_batch"]), int(r["seed"]))
        diff = abs(maes[key] - float(r["MAE_uW"]))
        max_difference = max(max_difference, diff)
        assert diff < 1e-10
    for r in rows("summary.csv"):
        values = [v for (g, m, n, _), v in maes.items() if (g, m, n) == (r["group"], r["model"], int(r["augmentation_per_batch"]))]
        assert abs(statistics.mean(values) - float(r["MAE_uW_mean"])) < 1e-10
        sd = statistics.stdev(values) if len(values) > 1 else 0.
        assert abs(sd - float(r["MAE_uW_seed_SD"])) < 1e-10
        chosen = int(r["augmentation_per_batch"]) == choices[r["group"], r["model"]]
        assert str(chosen) == r["selected_on_validation"]
    previous = rows("test_predictions.csv", ROOT)
    baseline = defaultdict(dict)
    for r in previous:
        if r["model"] != "PinGNN":
            continue
        assert float(r["y_uW"]) == targets[r["id"]]
        key = (r["group"], int(r["seed"]))
        baseline[key][r["id"]] = abs(float(r["prediction_uW"]) - float(r["y_uW"]))
        if r["group"] in protocol["groups"]:
            assert baseline[key][r["id"]] == errors[r["group"], "PinGNN", 8, int(r["seed"])][r["id"]]
    def mean_errors(group, count=None):
        if count is None:
            return np.asarray([statistics.mean(baseline[group, seed][sid] for seed in (0, 1, 2)) for sid in ids])
        return np.asarray([statistics.mean(errors[group, "PinGNN", count, seed][sid] for seed in (0, 1, 2)) for sid in ids])
    names = sorted(set(families.values()))
    positions = [np.asarray([i for i, sid in enumerate(ids) if families[sid] == name]) for name in names]
    draws = np.random.default_rng(20261028).integers(0, 27, size=(5000, 27))
    samples = [np.concatenate([positions[f] for f in draw]) for draw in draws]
    controls = {"real_only": mean_errors("real_only"), "extra_real": mean_errors("extra_real"),
                "validation_selected_frequency": mean_errors("frequency_stitch", choices["frequency_stitch", "PinGNN"]),
                "validation_selected_real_stitch": mean_errors("real_stitch", choices["real_stitch", "PinGNN"]),
                "original_50percent_ELDA": mean_errors("elda_stitch", 8)}
    ours = mean_errors("elda_stitch", choices["elda_stitch", "PinGNN"])
    max_ci_difference = 0.
    for r in rows("paired_comparisons.csv"):
        delta = ours - controls[r["control"]]
        values = np.asarray([delta[sample].mean() for sample in samples])
        low, high = np.percentile(values, [2.5, 97.5])
        diff = max(abs(low - float(r["family_CI95_low_uW"])), abs(high - float(r["family_CI95_high_uW"])))
        max_ci_difference = max(max_ci_difference, diff)
        assert diff < 1e-10
        assert abs(delta.mean() - float(r["ELDA_minus_control_uW"])) < 1e-10
    before = (OUT / "validation_selection.json").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns
    assert before
    report = {"passed": True, "predictor_grid_cells": 36, "GNN_fits": 36, "additional_Ridge_fits": 24,
              "prediction_sets": 60, "prediction_rows": len(prediction_rows), "all_validation_choices_match_minimum": True,
              "original_50percent_predictions_unchanged": True, "selection_saved_before_new_test_scores": before,
              "maximum_independent_MAE_difference_uW": max_difference,
              "maximum_independent_CI_endpoint_difference_uW": max_ci_difference,
              "bootstrap_replicates": len(samples), "scope": protocol["bootstrap"]["scope"]}
    (OUT / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
