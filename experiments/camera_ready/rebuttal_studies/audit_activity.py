"""Independent output-snapshot, prediction and family-bootstrap audit."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "run_20261027_activity"


def read(name):
    return json.loads((OUT / name).read_text())


def csv_rows(name):
    with (OUT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protocol = read("frozen_protocol.json")
    assert all(digest(p) == value for p, value in protocol["source_sha256"].items())
    assert digest(OUT / "nangate45_behavioral.v") == protocol["behavioral_library_sha256"]
    samples = [json.loads(s) for s in (OUT / "dataset.jsonl").open()]
    assert len(samples) == 1981 and len({r["id"] for r in samples}) == 1981
    assert digest(OUT / "dataset.jsonl") == read("label_audit.json")["dataset_sha256"]
    max_label_difference, total_vectors = 0., 0
    for item in samples:
        assert "max_arrival_ns" not in item and "dynamic_power_uW" not in item
        folder = OUT / "labels" / item["id"]
        assert digest(folder / "responses.hex") == item["response_sha256"]
        assert digest(folder / "patterns.hex") == item["pattern_sha256"]
        assert digest(item["netlist"]) == item["netlist_sha256"]
        values = [int(s, 16) for s in (folder / "responses.hex").read_text().splitlines()]
        assert len(values) == 4096 and max(values) < 1 << item["outputs"]
        # Reference bin(...).count('1') is deliberately separate from the
        # labeler's integer.bit_count() implementation.
        flips = sum(bin(a ^ b).count("1") for a, b in zip(values, values[1:]))
        denominator = (len(values) - 1) * item["outputs"]
        label = flips / denominator
        assert flips == item["transitions"] and denominator == item["denominator"]
        max_label_difference = max(max_label_difference, abs(label - item["toggle_fraction"]))
        assert abs(label - item["toggle_fraction"]) < 1e-15
        total_vectors += len(values)
    selection = read("validation_selection.json")
    chosen = {}
    for group in protocol["groups"]:
        for model in ("PinGNN", "SimpleRidge", "CellCountRidge"):
            options = [r for r in selection["grid"] if r["group"] == group and r["model"] == model]
            expected = min(options, key=lambda r: (r["validation_MAE_fraction"], {8: 0, 4: 1, 12: 2, 0: 0}[r["augmentation_per_batch"]]))
            assert expected == next(r for r in selection["selected"] if r["group"] == group and r["model"] == model)
            chosen[group, model] = expected["augmentation_per_batch"]
    indexed = {r["id"]: r for r in samples}
    predictions = csv_rows("test_predictions.csv")
    errors = defaultdict(dict)
    families = {}
    for r in predictions:
        key = (r["group"], r["model"], int(r["augmentation_per_batch"]), int(r["seed"]))
        assert r["id"] not in errors[key]
        assert float(r["y_fraction"]) == indexed[r["id"]]["toggle_fraction"]
        errors[key][r["id"]] = abs(float(r["prediction_fraction"]) - float(r["y_fraction"]))
        families[r["id"]] = r["family"]
    ids = sorted(families)
    assert len(ids) == 256 and len(set(families.values())) == 27 and len(errors) == 55
    assert len(predictions) == 14080
    assert all(set(e) == set(ids) for e in errors.values())
    maes = {k: statistics.mean(e.values()) for k, e in errors.items()}
    max_mae_difference = 0.
    for r in csv_rows("per_seed.csv"):
        key = (r["group"], r["model"], int(r["augmentation_per_batch"]), int(r["seed"]))
        difference = abs(maes[key] - float(r["MAE_fraction"]))
        max_mae_difference = max(max_mae_difference, difference)
        assert difference < 1e-12
    for r in csv_rows("summary.csv"):
        values = [v for (g, m, n, s), v in maes.items() if (g, m, n) == (r["group"], r["model"], int(r["augmentation_per_batch"]))]
        assert abs(statistics.mean(values) - float(r["MAE_fraction_mean"])) < 1e-12
        assert abs(statistics.mean(values) * 100 - float(r["MAE_percentage_points_mean"])) < 1e-10
    names = sorted(set(families.values()))
    positions = [np.asarray([i for i, sid in enumerate(ids) if families[sid] == family]) for family in names]
    draws = np.random.default_rng(20261029).integers(0, 27, size=(5000, 27))
    bootstrap_indices = [np.concatenate([positions[f] for f in draw]) for draw in draws]
    def mean_errors(group):
        count = chosen[group, "PinGNN"]
        return np.asarray([statistics.mean(errors[group, "PinGNN", count, seed][sid] for seed in (0, 1, 2)) for sid in ids])
    ours = mean_errors("elda_stitch")
    max_ci_difference = 0.
    for r in csv_rows("paired_comparisons.csv"):
        delta = ours - mean_errors(r["control"])
        direct = [delta[ix].mean() for ix in bootstrap_indices]
        low, high = np.percentile(direct, [2.5, 97.5])
        difference = max(abs(low - float(r["family_CI95_low_fraction"])), abs(high - float(r["family_CI95_high_fraction"])))
        max_ci_difference = max(max_ci_difference, difference)
        assert difference < 1e-12
    assert (OUT / "validation_selection.json").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns
    report = {"passed": True, "labels": len(samples), "vectors_independently_recounted": total_vectors,
              "prediction_sets": len(errors), "prediction_rows": len(predictions), "test_samples": len(ids), "test_families": len(names),
              "maximum_label_difference_fraction": max_label_difference, "maximum_MAE_difference_fraction": max_mae_difference,
              "maximum_CI_endpoint_difference_fraction": max_ci_difference, "all_validation_choices_match_minimum": True,
              "validation_selection_saved_before_test_scores": True,
              "scope": protocol["bootstrap"]["scope"], "audit_script_sha256": digest(Path(__file__))}
    (OUT / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
