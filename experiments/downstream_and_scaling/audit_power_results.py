"""Independent checks of saved power labels, predictions and family intervals."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "run_20261027_power"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(name):
    with (OUT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def unchanged_input(record):
    return (digest(record["netlist"]) == record["sha256"] and
            digest(Path(record["netlist"]).with_name("label.tcl")) == record["timing_setup_sha256"])


def main():
    rows = [json.loads(line) for line in (OUT / "dataset.jsonl").open()]
    indexed = {r["id"]: r for r in rows}
    assert len(indexed) == len(rows) == 1981
    for row in rows:
        assert "max_arrival_ns" not in row
        assert row["unit"] == "uW"
        assert abs(row["dynamic_power_uW"] - row["internal_power_uW"] - row["switching_power_uW"]) < 1e-10
        assert abs(row["total_power_uW"] - row["dynamic_power_uW"] - row["leakage_power_uW"]) < max(1e-9, row["total_power_uW"] * 2e-7)
    manifest = read(OUT / "netlist_manifest.json")
    with ThreadPoolExecutor(max_workers=12) as pool:
        unchanged = all(pool.map(unchanged_input, manifest))
    assert unchanged
    protocol = read(OUT / "frozen_protocol.json")
    changes = read(OUT / "implementation_changes.json") if (OUT / "implementation_changes.json").exists() else None
    for path, value in protocol["source_sha256"].items():
        if digest(path) != value:
            assert path == str(HERE / "power_downstream.py") and changes
            assert digest(OUT / "power_downstream.frozen.py") == value == changes["frozen_script_sha256"]
            assert digest(path) == changes["current_script_sha256"] and changes["before_any_test_scoring"]
            assert digest(OUT / "frozen_protocol.json") == changes["unchanged_frozen_protocol_sha256"]
    predictions = csv_rows("test_predictions.csv")
    errors = defaultdict(dict)
    for r in predictions:
        assert float(r["y_uW"]) == indexed[r["id"]]["dynamic_power_uW"]
        key = (r["group"], r["model"], int(r["seed"]))
        assert r["id"] not in errors[key]
        errors[key][r["id"]] = abs(float(r["prediction_uW"]) - float(r["y_uW"]))
    assert len(errors) == 25
    test_ids = sorted(r["id"] for r in rows if r["split"] == "test")
    assert len(test_ids) == 256 and all(set(e) == set(test_ids) for e in errors.values())
    maes = {key: statistics.mean(e.values()) for key, e in errors.items()}
    max_mae_difference = 0.
    for r in csv_rows("per_seed.csv"):
        key = (r["group"], r["model"], int(r["seed"]))
        difference = abs(maes[key] - float(r["MAE_uW"]))
        max_mae_difference = max(max_mae_difference, difference)
        assert difference < 1e-10
    for r in csv_rows("summary.csv"):
        values = [v for (group, model, _), v in maes.items() if group == r["group"] and model == r["model"]]
        assert abs(statistics.mean(values) - float(r["MAE_uW_mean"])) < 1e-10
        sd = statistics.stdev(values) if len(values) > 1 else 0.
        assert abs(sd - float(r["MAE_uW_seed_SD"])) < 1e-10
    families = sorted({indexed[s]["family"] for s in test_ids})
    assert len(families) == 27
    positions = [np.asarray([i for i, s in enumerate(test_ids) if indexed[s]["family"] == family]) for family in families]
    draws = np.random.default_rng(20261027).integers(0, 27, size=(5000, 27))
    samples = [np.concatenate([positions[f] for f in draw]) for draw in draws]
    mean_errors = {g: np.asarray([statistics.mean(errors[(g, "PinGNN", seed)][s] for seed in (0, 1, 2)) for s in test_ids])
                   for g in protocol["controls"]}
    max_ci_difference = 0.
    for r in csv_rows("paired_comparisons.csv"):
        delta = mean_errors["elda_stitch"] - mean_errors[r["control"]]
        # Directly resample all partition indices, rather than use the training
        # script's family-sum/count aggregation implementation.
        boot = np.asarray([delta[sample].mean() for sample in samples])
        low, high = np.percentile(boot, [2.5, 97.5])
        difference = max(abs(low - float(r["family_CI95_low_uW"])), abs(high - float(r["family_CI95_high_uW"])))
        max_ci_difference = max(max_ci_difference, difference)
        assert difference < 1e-10
        assert abs(delta.mean() - float(r["ELDA_minus_control_uW"])) < 1e-10
    all_fits_first = (OUT / "training_complete.json").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns
    assert all_fits_first
    result = {"passed": True, "labels": len(rows), "prediction_sets": len(errors), "prediction_rows": len(predictions),
              "test_samples": len(test_ids), "test_families": len(families), "netlists_and_original_setups_unchanged": unchanged,
              "maximum_independent_MAE_difference_uW": max_mae_difference,
              "maximum_independent_CI_endpoint_difference_uW": max_ci_difference,
              "all_fits_saved_before_test_scores": all_fits_first,
              "bootstrap_replicates": len(samples), "audit_script_sha256": digest(Path(__file__))}
    (OUT / "independent_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
