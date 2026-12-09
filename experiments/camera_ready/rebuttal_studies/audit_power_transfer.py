"""Independent checks of the finite power-transfer experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "run_20261027_power"
OUT = ROOT / "transfer_search"


def read(name):
    return json.loads((OUT / name).read_text())


def rows(name, root=OUT):
    with (root / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    protocol = read("frozen_protocol.json")
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == value for p, value in protocol["source_sha256"].items())
    selection = read("validation_selection.json")
    choices = {}
    for group in protocol["groups"]:
        options = [r for r in selection["grid"] if r["group"] == group]
        expected = min(options, key=lambda r: (r["mean_validation_MAE_uW"], {2500: 0, 1250: 1, 3750: 2}[r["pretraining_updates"]]))
        assert expected == next(r for r in selection["selected"] if r["group"] == group)
        choices[group] = expected["pretraining_updates"]
    errors, targets, families = defaultdict(dict), {}, {}
    predictions = rows("test_predictions.csv")
    for r in predictions:
        key = (r["group"], int(r["pretraining_updates"]), int(r["seed"]))
        assert r["id"] not in errors[key]
        errors[key][r["id"]] = abs(float(r["prediction_uW"]) - float(r["y_uW"]))
        if r["id"] in targets:
            assert targets[r["id"]] == float(r["y_uW"])
        targets[r["id"]] = float(r["y_uW"])
        families[r["id"]] = r["family"]
    ids = sorted(targets)
    assert len(ids) == 256 and len(set(families.values())) == 27 and len(errors) == 27 and len(predictions) == 6912
    assert all(set(e) == set(ids) for e in errors.values())
    maes = {k: statistics.mean(e.values()) for k, e in errors.items()}
    max_difference = 0.
    for r in rows("per_seed.csv"):
        key = (r["group"], int(r["pretraining_updates"]), int(r["seed"]))
        difference = abs(maes[key] - float(r["MAE_uW"]))
        max_difference = max(max_difference, difference)
        assert difference < 1e-12
        assert int(r["selected_step"]) > int(r["pretraining_updates"])
        assert int(r["finetuning_updates"]) + int(r["pretraining_updates"]) == 5000
    for r in rows("summary.csv"):
        values = [v for (g, n, _), v in maes.items() if (g, n) == (r["group"], int(r["pretraining_updates"]))]
        assert abs(statistics.mean(values) - float(r["MAE_uW_mean"])) < 1e-12
        assert abs(statistics.stdev(values) - float(r["MAE_uW_seed_SD"])) < 1e-12
    baseline = defaultdict(dict)
    for r in rows("test_predictions.csv", ROOT):
        if r["model"] == "PinGNN":
            assert float(r["y_uW"]) == targets[r["id"]]
            baseline[r["group"], int(r["seed"])][r["id"]] = abs(float(r["prediction_uW"]) - float(r["y_uW"]))
    def old(group):
        return np.asarray([statistics.mean(baseline[group, seed][sid] for seed in (0, 1, 2)) for sid in ids])
    def new(group):
        return np.asarray([statistics.mean(errors[group, choices[group], seed][sid] for seed in (0, 1, 2)) for sid in ids])
    controls = {"real_only": old("real_only"), "extra_real": old("extra_real"),
                "frequency_transfer": new("frequency_stitch"), "real_stitch_transfer": new("real_stitch"),
                "original_50percent_ELDA_mix": old("elda_stitch")}
    names = sorted(set(families.values()))
    indices = [np.asarray([i for i, sid in enumerate(ids) if families[sid] == name]) for name in names]
    draws = np.random.default_rng(20261030).integers(0, 27, size=(5000, 27))
    samples = [np.concatenate([indices[f] for f in draw]) for draw in draws]
    ours = new("elda_stitch")
    max_ci_difference = 0.
    for r in rows("paired_comparisons.csv"):
        delta = ours - controls[r["control"]]
        low, high = np.percentile([delta[ix].mean() for ix in samples], [2.5, 97.5])
        difference = max(abs(low - float(r["family_CI95_low_uW"])), abs(high - float(r["family_CI95_high_uW"])))
        max_ci_difference = max(max_ci_difference, difference)
        assert difference < 1e-12
    before = (OUT / "validation_selection.json").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns
    assert before
    report = {"passed": True, "GNN_fits": 27, "prediction_rows": len(predictions), "test_samples": len(ids), "test_families": len(names),
              "all_validation_choices_match_minimum": True, "all_selected_checkpoints_in_real_finetuning": True,
              "maximum_MAE_difference_uW": max_difference, "maximum_CI_endpoint_difference_uW": max_ci_difference,
              "validation_selection_saved_before_test_scores": before, "scope": protocol["bootstrap"]["scope"]}
    (OUT / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
