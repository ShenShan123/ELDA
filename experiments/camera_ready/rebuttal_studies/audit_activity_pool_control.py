"""Recount saved simulation responses and independently recompute pool comparisons."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from activity_pool_control import OUT, POOL_SEEDS, SEEDS, check, cohorts, control_errors, pool_dir
from audit_frozen import read, sha, write
from build_downstream import load_jsonl


def audit():
    import torch
    torch.set_num_threads(2)
    protocol = check()
    label_difference = 0.
    labels_n = 0
    for seed in POOL_SEEDS:
        rows = load_jsonl(OUT / f"pool_{seed}" / "dataset.jsonl")
        assert len(rows) == 256
        assert len({r["graph"]["structure_fingerprint"] for r in rows}) == 256
        actual_components = {c["sha256"] for r in rows for c in read(r["recipe"])["components"]}
        assert len(actual_components) == read(pool_dir(seed) / "label_audit.json")["unique_used_component_files"] <= 39
        for row in rows:
            directory = OUT / f"pool_{seed}" / "labels" / row["id"]
            values = [int(line, 16) for line in (directory / "responses.hex").read_text().splitlines()]
            assert len(values) == 4096 and all(0 <= v < 2 ** row["outputs"] for v in values)
            count = sum(bin(x ^ y).count("1") for x, y in zip(values, values[1:]))
            assert count == row["transitions"] and row["denominator"] == 4095 * row["outputs"]
            difference = abs(count / (4095 * row["outputs"]) - row["toggle_fraction"])
            label_difference = max(label_difference, difference)
            assert row["identity"]["protocol_sha256"] == sha(OUT / "frozen_protocol.json")
            labels_n += 1
    assert labels_n == 1280 and label_difference == 0
    fits = read(OUT / "all_fits_complete.json")["fits"]
    assert len(fits) == 15
    assert {(r["pool_seed"], r["seed"]) for r in fits} == {(p, s) for p in POOL_SEEDS for s in SEEDS}
    for fit in fits:
        path = Path(fit["checkpoint_path"])
        assert fit["checkpoint_sha256"] == sha(path) and fit["parameter_count"] == 81521
        trace = read(path.with_suffix(".trace.json"))
        best = min(trace, key=lambda r: r["validation_MAE_fraction"])
        assert trace[-1]["step"] == 5000 and best["step"] == fit["selected_step"]
        assert abs(best["validation_MAE_fraction"] - fit["validation_MAE_fraction"]) < 1e-15
    assert (OUT / "all_fits_complete.json").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns
    with (OUT / "test_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 15 * 256 * 2
    _, _, tests = cohorts()
    result = read(OUT / "results.json")
    max_mae_diff, max_ci_diff = 0., 0.
    for cohort, test in tests.items():
        indexed = {(int(r["pool_seed"]), int(r["seed"]), r["id"]): r for r in rows if r["cohort"] == cohort}
        assert len(indexed) == 15 * len(test)
        array = np.empty((5, 3, len(test)))
        for pi, pool in enumerate(POOL_SEEDS):
            for si, seed in enumerate(SEEDS):
                for ti, item in enumerate(test):
                    r = indexed[pool, seed, item["id"]]
                    assert r["family"] == item["family"] and abs(float(r["target_fraction"]) - item["y"]) < 1e-15
                    array[pi, si, ti] = abs(float(r["prediction_fraction"]) - item["y"])
        summary = next(r for r in result["summary"] if r["cohort"] == cohort)
        max_mae_diff = max(max_mae_diff, abs(summary["MAE_fraction"] - array.mean()))
        families = [r["family"] for r in test]
        names = sorted(set(families))
        indices = [np.asarray([i for i, fam in enumerate(families) if fam == name]) for name in names]
        counts = np.asarray([len(ix) for ix in indices])
        rng = np.random.default_rng(20261032)
        fd = rng.integers(len(names), size=(5000, len(names)))
        pd = rng.integers(5, size=(5000, 5))
        for group, errors in control_errors(cohort, test).items():
            comparison = next(r for r in result["comparisons"] if r["cohort"] == cohort and r["control"] == group)
            delta = array.mean(1) - errors.mean(0)
            sums = np.column_stack([delta[:, ix].sum(1) for ix in indices])
            weights_f = np.asarray([np.bincount(row, minlength=len(names)) for row in fd])
            weights_p = np.asarray([np.bincount(row, minlength=5) for row in pd])
            samples = np.einsum("bi,ij,bj->b", weights_p, sums, weights_f) / (5 * (weights_f @ counts))
            interval = np.quantile(samples, [.025, .975])
            max_ci_diff = max(max_ci_diff, abs(interval[0] - comparison["pool_family_CI95_low"]),
                              abs(interval[1] - comparison["pool_family_CI95_high"]))
            max_mae_diff = max(max_mae_diff, abs(delta.mean() - comparison["delta_fraction"]))
    assert max_mae_diff < 1e-12 and max_ci_diff < 1e-12
    record = {"passed": True, "labels_recounted": labels_n, "label_difference_max": label_difference,
        "GNN_fits": len(fits), "prediction_rows": len(rows), "prediction_sets": 30,
        "MAE_difference_max_fraction": max_mae_diff, "CI_difference_max_fraction": max_ci_diff,
        "source_hashes_unchanged": True, "all_fits_complete_before_scoring": True,
        "scope": "Five existing pools, fixed50% mix, exploratory follow-up on two previously used cohorts",
        "auditor_sha256": sha(Path(__file__)), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    write(OUT / "independent_audit.json", record)
    print(json.dumps(record, indent=2))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    result = read(OUT / "results.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, cohort, title in zip(axes, ("original", "previous_confirmation"), ("Original 256 real partitions", "Additional 256 real partitions")):
        rows = sorted([r for r in result["per_pool"] if r["cohort"] == cohort], key=lambda r: r["pool_seed"])
        ax.errorbar(range(1, 6), [r["MAE_fraction_mean"] * 100 for r in rows],
                    yerr=[r["MAE_seed_SD_fraction"] * 100 for r in rows], fmt="o", capsize=4, color="#236caa", label="ELDA, cap39 (mean ± seed SD)")
        for group, color, label in (("real_only", "#686868", "Real-only"), ("frequency_stitch", "#cf7830", "+Frequency, 39 components")):
            r = next(r for r in result["comparisons"] if r["cohort"] == cohort and r["control"] == group)
            ax.axhline(r["control_MAE_fraction"] * 100, color=color, linestyle="--", label=label)
        ax.set_title(title)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Existing label-blind pool draw")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Switching-activity MAE (percentage points)")
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle("Fixed 50% augmentation; 64 real labels; three predictor seeds per pool")
    fig.text(.5, .01, "All five pools retained. Cohorts share 19 families. Error bars describe training seeds, not confidence intervals.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .045, 1, .95))
    fig.savefig(OUT / "activity_pool39.pdf", bbox_inches="tight")
    fig.savefig(OUT / "activity_pool39.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    audit()
    plot()
