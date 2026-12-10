"""Independent audit and plot of the single frozen confirmation cohort."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "run_20261027_confirmation"


def read(name):
    return json.loads((OUT / name).read_text())


def rows(name):
    with (OUT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    refs = read("selection_refs.json")
    assert all(digest(p) == value for p, value in refs["source_sha256"].items())
    act = json.loads((HERE / "run_20261027_activity/validation_selection.json").read_text())
    transfer = json.loads((HERE / "run_20261027_power/transfer_search/validation_selection.json").read_text())
    for fit in refs["fits"]:
        group, seed = fit["group"], fit["seed"]
        if fit["task"] == "activity":
            n = next(r["augmentation_per_batch"] for r in act["selected"] if r["group"] == group and r["model"] == "PinGNN")
            expected = next(r for r in act["fits"] if r["group"] == group and r["augmentation_per_batch"] == n and r["seed"] == seed)
        elif group in ("real_only", "extra_real"):
            expected = json.loads((HERE / "run_20261027_power/training" / f"R64_{group}_seed{seed}.metadata.json").read_text())
        else:
            n = next(r["pretraining_updates"] for r in transfer["selected"] if r["group"] == group)
            expected = next(r for r in transfer["fits"] if r["group"] == group and r["pretraining_updates"] == n and r["seed"] == seed)
        assert fit["checkpoint_path"] == expected["checkpoint_path"] and fit["checkpoint_sha256"] == expected["checkpoint_sha256"]
    cohort = [json.loads(line) for line in (OUT / "cohort.jsonl").open()]
    data = [json.loads(line) for line in (OUT / "dataset.jsonl").open()]
    old = [json.loads(line) for line in (HERE / "run_20261025/dataset/dataset.jsonl").open()]
    assert len(cohort) == len(data) == len({r["id"] for r in data})
    assert digest(OUT / "dataset.jsonl") == read("label_audit.json")["dataset_sha256"]
    old_fingerprints = {r["graph"]["structure_fingerprint"] for r in old}
    assert not (old_fingerprints & {r["graph"]["structure_fingerprint"] for r in cohort})
    old_paths = set()
    for r in old:
        if r["source"] == "real":
            recipe = json.loads(Path(r["recipe"]).read_text())
            old_paths.update(c["source_graph"] for c in recipe["components"] if c.get("source_graph"))
    assert not (old_paths & {r["source_graph"] for r in cohort})
    old_test_families = {r["family"] for r in old if r["split"] == "test"}
    indexed = {r["id"]: r for r in data}
    max_label_difference = 0.
    for r in data:
        assert digest(r["netlist"]) == r["netlist_sha256"]
        folder = OUT / "labels" / r["id"]
        response = folder / "activity/responses.hex"
        assert digest(response) == r["activity"]["response_sha256"]
        assert digest(folder / "activity/patterns.hex") == r["activity"]["pattern_sha256"]
        values = [int(s, 16) for s in response.read_text().splitlines()]
        assert len(values) == 4096
        width = r["activity"]["outputs"]
        assert width == r["graph"]["globals"][3] and r["activity"]["inputs"] == r["graph"]["globals"][2]
        flips = sum(bin(a ^ b).count("1") for a, b in zip(values, values[1:]))
        fraction = flips / ((len(values) - 1) * width)
        assert fraction == r["activity"]["toggle_fraction"]
        line = next(s for s in (folder / "power.log").read_text().splitlines() if s.startswith("Total "))
        powers = [float(s) for s in line.split()[1:5]]
        target = (powers[0] + powers[1]) * 1e6
        difference = abs(target - r["power"]["dynamic_power_uW"])
        max_label_difference = max(max_label_difference, difference)
        assert difference < 1e-12
    errors, families = defaultdict(dict), {}
    predictions = rows("test_predictions.csv")
    for r in predictions:
        key = (r["task"], r["group"], int(r["seed"]))
        assert r["id"] not in errors[key]
        target = indexed[r["id"]]["activity"]["toggle_fraction"] if r["task"] == "activity" else indexed[r["id"]]["power"]["dynamic_power_uW"]
        assert float(r["target"]) == target
        errors[key][r["id"]] = abs(float(r["prediction"]) - target)
        families[r["id"]] = r["family"]
    ids = sorted(indexed)
    assert len(errors) == 30 and len(predictions) == 30 * len(ids)
    assert all(set(e) == set(ids) for e in errors.values())
    max_mae_difference = 0.
    for r in rows("summary.csv"):
        values = [statistics.mean(errors[r["task"], r["group"], seed].values()) for seed in (0, 1, 2)]
        difference = abs(statistics.mean(values) - float(r["MAE_mean"]))
        max_mae_difference = max(max_mae_difference, difference)
        assert difference < 1e-12
        assert abs(statistics.stdev(values) - float(r["MAE_seed_SD"])) < 1e-12
    names = sorted(set(families.values()))
    positions = [np.asarray([i for i, sid in enumerate(ids) if families[sid] == name]) for name in names]
    draws = np.random.default_rng(20261031).integers(0, len(names), size=(5000, len(names)))
    bootstrap_indices = [np.concatenate([positions[f] for f in draw]) for draw in draws]
    def mean_errors(task, group):
        return np.asarray([statistics.mean(errors[task, group, seed][sid] for seed in (0, 1, 2)) for sid in ids])
    max_ci_difference = 0.
    for r in rows("paired_comparisons.csv"):
        delta = mean_errors(r["task"], "elda_stitch") - mean_errors(r["task"], r["control"])
        values = [delta[ix].mean() for ix in bootstrap_indices]
        low, high, low975, high975 = np.percentile(values, [2.5, 97.5, 1.25, 98.75])
        for actual, key in ((low, "family_CI95_low"), (high, "family_CI95_high"), (low975, "family_CI97p5_low"), (high975, "family_CI97p5_high")):
            difference = abs(actual - float(r[key]))
            max_ci_difference = max(max_ci_difference, difference)
            assert difference < 1e-12
    first_activity_label = min((OUT / "labels" / r["id"] / "activity/label.json").stat().st_mtime_ns for r in data)
    assert (OUT / "cohort.jsonl").stat().st_mtime_ns < (OUT / "selection_refs.json").stat().st_mtime_ns < first_activity_label
    before = (OUT / "selection_refs.json").stat().st_mtime_ns < (OUT / "dataset.jsonl").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns
    assert before
    report = {"passed": True, "samples": len(ids), "families": len(names), "prediction_sets": len(errors), "prediction_rows": len(predictions),
              "families_shared_with_prior_test": len(set(names) & old_test_families),
              "families_not_in_prior_test": sorted(set(names) - old_test_families),
              "new_source_paths_and_WL_fingerprints_disjoint": True, "all_simulation_snapshots_independently_recounted": True,
              "maximum_power_label_difference_uW": max_label_difference, "maximum_MAE_difference": max_mae_difference,
              "maximum_CI_endpoint_difference": max_ci_difference, "model_choices_frozen_before_labels_and_test": before,
              "cohort_and_model_choices_frozen_before_first_simulation_label": True,
              "confidence_intervals": "95% and97.5% family percentile bootstrap; two primary contrasts frozen before labels.",
              "scope": "Disjoint partitions, with overlap in previously tested held-out families; no claim of fully new-family confirmation."}
    (OUT / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(rows("summary.csv"), len(ids), len(names))
    print(json.dumps(report, indent=2))


def plot(summary, n, families):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ("real_only", "real_stitch", "frequency_stitch", "elda_stitch", "extra_real")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for task, ax, title, scale, unit in (("activity", axes[0], "Output activity (selected mixture)", 100, "percentage points"),
                                       ("power", axes[1], "Dynamic power (selected transfer)", 1, "µW")):
        vals = {r["group"]: r for r in summary if r["task"] == task}
        ax.bar(np.arange(5), [float(vals[g]["MAE_mean"]) * scale for g in order],
               yerr=[float(vals[g]["MAE_seed_SD"]) * scale for g in order], capsize=3,
               color=["#89949f", "#89949f", "#89949f", "#2878b5", "#669a81"])
        ax.set_xticks(np.arange(5), ["Real only", "+ Real stitch", "+ Frequency", "+ ELDA", "+ Extra real"], rotation=25, ha="right")
        ax.set_title(title)
        ax.set_ylabel(f"New real partition MAE ({unit})")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Fixed-model confirmation: {n} new partitions, {families} held-out families")
    fig.text(.5, .015, "No new training or tuning; 3 seeds, seed SD. Disjoint objects; families may overlap prior tests.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, .93))
    fig.savefig(OUT / "confirmation_mae.pdf")
    fig.savefig(OUT / "confirmation_mae.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
