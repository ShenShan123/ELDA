"""Equal-budget, validation-selected power augmentation mixture exploration.

The initial 50% power results were observed before this study. All new fits and
all grid outcomes are retained; no test-outcome-dependent stopping rule.
"""
from __future__ import annotations

import argparse
import datetime
import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write, write_csv
from power_downstream import OUT as ROOT, data, rename_units

OUT = ROOT / "mixture_search"
GROUPS = ("elda_stitch", "frequency_stitch", "real_stitch")
COUNTS = (2, 4, 8, 12)
SEEDS = (0, 1, 2)
TIES = {8: 0, 4: 1, 2: 2, 12: 3}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status(stage, **extra):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **extra})


def freeze():
    OUT.mkdir(exist_ok=True)
    source_files = (ROOT / "dataset.jsonl", ROOT / "frozen_protocol.json", ROOT / "training_complete.json", ROOT / "summary.csv",
                    ROOT / "test_predictions.csv", ROOT / "per_seed.csv", HERE / "train_downstream.py",
                    HERE / "power_downstream.py", Path(__file__))
    obj = {
        "name": "Exploratory dynamic-power augmentation-mixture study", "client_date": "2026-10-27",
        "prior_results_observed": "The complete fixed-50% power experiment, including its negative ELDA primary outcome, was observed before designing this grid.",
        "groups": list(GROUPS), "augmentation_per_batch": list(COUNTS), "batch_size": 16,
        "augmentation_percent": [12.5, 25, 50, 75], "real_budget": 64, "augmentation_pool_size": 256,
        "predictor_seeds": list(SEEDS), "new_GNN_fits": 27, "reused_50percent_GNN_fits": 9, "parity_GNN_fits": 1,
        "fixed": "Exact original power labels, graph features, splits, predictor, base-only scalers, optimizer, 5000 updates and validation checkpoint rule. No generator training/sampling or new netlists.",
        "selection": "For each method and predictor, choose ONE mixture minimizing mean real-validation MAE (3 seeds for GNN); ties prefer 50%,25%,12.5%,75%. No per-seed ratio selection.",
        "additional_predictors": ["SimpleRidge", "CellCountRidge"],
        "ridge_mixture": "Use the same fractions as training-objective weights, with fixed alpha=1 and base-only feature normalization; 50% must reproduce the original Ridge implementation.",
        "evaluation": "Complete every predeclared fit, save validation selections, then evaluate ALL grid points on test. Preserve initial 50% outcomes and report exploratory scope.",
        "stopping_rule": "Complete this entire finite grid irrespective of whether it produces positive test outcomes; no stopping at first positive seed/configuration.",
        "primary_comparison": "Validation-selected ELDA GNN versus original real-only GNN",
        "secondary_comparisons": ["validation-selected Frequency", "validation-selected real stitching", "original 50% ELDA", "extra real"],
        "bootstrap": {"replicates": 5000, "seed": 20261028, "unit": "held-out family", "delta": "ELDA minus control; negative favors ELDA",
                      "scope": "Conditional on fixed pools, observed seeds and validation selections; not a new independent confirmation set, not adjusted for multiple comparisons or adaptive study design."},
        "known_limitations": ["ELDA/Frequency component-pool diversity differs (103 vs39 used modules).",
                              "Existing real test set has been used in earlier timing and 50% power experiments.",
                              "Vectorless pre-layout power under fixed activity assumptions; one library."],
        "source_sha256": {str(p): sha(p) for p in source_files},
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == obj
    else:
        write(target, {**obj, "created_utc": now()})
    return read(target)


def check_sources():
    for path, expected in read(OUT / "frozen_protocol.json")["source_sha256"].items():
        assert sha(path) == expected, path


def weighted_ridge(base, augmentation, count, counts_only=False):
    import numpy as np
    key = "cell_counts" if counts_only else "simple"
    xb = np.stack([r[key] for r in base])
    mu, sd = xb.mean(0), np.maximum(xb.std(0), .05)
    items = base + augmentation
    x = (np.stack([r[key] for r in items]) - mu) / sd
    x = np.column_stack((x, np.ones(len(x))))
    y = np.asarray([r["y"] for r in items])
    fraction = count / 16
    weights = np.r_[np.full(len(base), 1 - fraction), np.full(len(augmentation), fraction * len(base) / len(augmentation))]
    regularizer = np.eye(x.shape[1])
    regularizer[-1, -1] = 0
    coef = np.linalg.solve(x.T @ (x * weights[:, None]) + regularizer, x.T @ (weights * y))
    return lambda rs: np.column_stack(((np.stack([r[key] for r in rs]) - mu) / sd, np.ones(len(rs)))) @ coef


def fit_job(group, count, seed, parity=False):
    import numpy as np
    import torch
    from torch import nn
    from train_downstream import Predictor, pack, predict
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _, _, cells, pins, base, val, _, groups = data()
    config = read(ROOT / "frozen_protocol.json")["predictor"]
    output = OUT / ("parity.pt" if parity else f"R64_{group}_aug{count}_seed{seed}.pt")
    metadata_path = output.with_suffix(".metadata.json")
    if metadata_path.exists():
        obj = read(metadata_path)
        assert sha(output) == obj["checkpoint_sha256"]
        assert obj["protocol_sha256"] == sha(OUT / "frozen_protocol.json")
        return obj
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.cat([r["numeric"] for r in base])
    g = torch.stack([r["globals"] for r in base])
    scalers = (x.mean(0), x.std(0, unbiased=False).clamp(min=.1), g.mean(0), g.std(0, unbiased=False).clamp(min=.1))
    ymean = float(np.mean([r["y"] for r in base]))
    ystd = max(float(np.std([r["y"] for r in base])), .01)
    model = Predictor(len(cells), len(pins), config["hidden"], config["layers"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    validation_y = np.asarray([r["y"] for r in val])
    best, best_step, best_state, trace = float("inf"), 0, None, []
    begin = time.monotonic()
    for step in range(1, config["max_steps"] + 1):
        model.train()
        chosen = rng.choices(base, k=16 - count) + rng.choices(groups[group], k=count)
        pred = model(pack(chosen, *scalers))
        target = torch.tensor([(r["y"] - ymean) / ystd for r in chosen])
        loss = nn.functional.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % config["validation_interval"] == 0 or step == config["max_steps"]:
            vp = predict(model, val, scalers, ymean, ystd)
            mae = float(np.abs(vp - validation_y).mean())
            trace.append({"step": step, "validation_MAE_uW": mae, "elapsed": time.monotonic() - begin})
            if mae < best:
                best, best_step = mae, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save({"model": best_state, "scalers": scalers, "ymean": ymean, "ystd": ystd, "best_step": best_step,
                "config": config, "seed": seed, "augmentation_per_batch": count, "real_per_batch": 16 - count,
                "label_unit": "uW", "target": "dynamic_power=internal+switching"}, output)
    write(output.with_suffix(".trace.json"), trace)
    obj = {"real_budget": 64, "group": group, "model": "PinGNN", "augmentation_per_batch": count,
           "augmentation_percent": count * 100 / 16, "seed": seed, "validation_MAE_uW": best,
           "selected_step": best_step, "training_seconds": time.monotonic() - begin,
           "parameter_count": sum(p.numel() for p in model.parameters()), "checkpoint_path": str(output),
           "checkpoint_sha256": sha(output), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    assert obj["parameter_count"] == 81521
    write(metadata_path, obj)
    return obj


def parity_check(metadata):
    import numpy as np
    import torch
    from train_downstream import fit_ridge
    torch.set_num_threads(2)
    original = torch.load(ROOT / "training/R64_elda_stitch_seed0.pt", map_location="cpu", weights_only=False)
    current = torch.load(OUT / "parity.pt", map_location="cpu", weights_only=False)
    prior_meta = read(ROOT / "training/R64_elda_stitch_seed0.metadata.json")
    difference = max(float((original["model"][name] - current["model"][name]).abs().max()) for name in original["model"])
    _, _, _, _, base, val, _, groups = data()
    ridge_difference = float(np.max(np.abs(fit_ridge(base, groups["elda_stitch"])(val) - weighted_ridge(base, groups["elda_stitch"], 8)(val))))
    obj = {"maximum_parameter_difference": difference,
           "validation_MAE_difference_uW": abs(metadata["validation_MAE_uW"] - prior_meta["validation_MAE_uW"]),
           "same_selected_step": original["best_step"] == current["best_step"],
           "Ridge_validation_prediction_max_difference_uW": ridge_difference}
    write(OUT / "parity_check.json", obj)
    assert difference < 1e-7 and obj["validation_MAE_difference_uW"] < 1e-10 and obj["same_selected_step"] and ridge_difference < 1e-10
    print("Original 50% GNN and Ridge parity passed.", flush=True)


def run(workers):
    freeze()
    status("parity")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        parity_check(pool.submit(fit_job, "elda_stitch", 8, 0, True).result())
        status("training", completed=0, planned=27)
        futures = [pool.submit(fit_job, group, count, seed) for group in GROUPS for count in COUNTS if count != 8 for seed in SEEDS]
        for index, future in enumerate(as_completed(futures), 1):
            record = future.result()
            status("training", completed=index, planned=27, last_fit={k: record[k] for k in ("group", "augmentation_percent", "seed", "validation_MAE_uW")})
            print({"completed": index, **record}, flush=True)
    select()


def select():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    check_sources()
    _, _, _, _, base, val, _, groups = data()
    yval = np.asarray([r["y"] for r in val])
    fits = []
    for group in GROUPS:
        for count in COUNTS:
            for seed in SEEDS:
                if count == 8:
                    obj = read(ROOT / "training" / f"R64_{group}_seed{seed}.metadata.json")
                    prior = next(r for r in read(ROOT / "training_complete.json")["fits"] if r["group"] == group and r["seed"] == seed)
                    assert obj == prior
                    obj.update(augmentation_per_batch=8, augmentation_percent=50.)
                else:
                    obj = read(OUT / f"R64_{group}_aug{count}_seed{seed}.metadata.json")
                fits.append(obj)
    assert len(fits) == 36
    grid = []
    for group in GROUPS:
        for count in COUNTS:
            part = [r for r in fits if r["group"] == group and r["augmentation_per_batch"] == count]
            assert {r["seed"] for r in part} == set(SEEDS)
            grid.append({"group": group, "model": "PinGNN", "augmentation_per_batch": count,
                         "augmentation_percent": count * 100 / 16, "validation_MAE_uW": sum(r["validation_MAE_uW"] for r in part) / 3})
            for name in ("SimpleRidge", "CellCountRidge"):
                values = weighted_ridge(base, groups[group], count, name == "CellCountRidge")(val)
                grid.append({"group": group, "model": name, "augmentation_per_batch": count,
                             "augmentation_percent": count * 100 / 16, "validation_MAE_uW": float(np.abs(values - yval).mean())})
    selected = []
    for group in GROUPS:
        for model in ("PinGNN", "SimpleRidge", "CellCountRidge"):
            options = [r for r in grid if r["group"] == group and r["model"] == model]
            selected.append(min(options, key=lambda r: (r["validation_MAE_uW"], TIES[r["augmentation_per_batch"]])))
    obj = {"created_utc": now(), "all_27_new_GNN_fits_complete": True,
           "selection_metric": "real validation MAE; mean of all 3 seeds for GNN",
           "selected": selected, "grid": grid, "fits": fits, "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    path = OUT / "validation_selection.json"
    if path.exists():
        assert {k: v for k, v in read(path).items() if k != "created_utc"} == {k: v for k, v in obj.items() if k != "created_utc"}
    else:
        write(path, obj)
    status("validation_selected", fits=36, new_fits=27)
    print("All new fits complete; validation selections frozen before new test evaluation.", flush=True)


def evaluate():
    import csv
    import numpy as np
    import torch
    from train_downstream import Predictor, metrics, predict
    torch.set_num_threads(2)
    check_sources()
    selection = read(OUT / "validation_selection.json")
    selection_sha = sha(OUT / "validation_selection.json")
    assert selection["all_27_new_GNN_fits_complete"]
    _, _, cells, pins, base, val, test, groups = data()
    ids = [r["id"] for r in test]
    y = np.asarray([r["y"] for r in test])
    families = [r["family"] for r in test]
    with (ROOT / "test_predictions.csv").open(newline="") as handle:
        original = list(csv.DictReader(handle))
    details, predictions, errors = [], [], {}
    def add(group, model, count, seed, values, validation_mae):
        key = (group, model, count, seed)
        assert key not in errors
        errors[key] = np.abs(values - y)
        details.append({"group": group, "model": model, "augmentation_per_batch": count, "augmentation_percent": count * 100 / 16,
                        "seed": seed, "validation_MAE_uW": validation_mae, **rename_units(metrics(y, values, families))})
        for sample, value in zip(test, values):
            predictions.append({"group": group, "model": model, "augmentation_per_batch": count,
                                "augmentation_percent": count * 100 / 16, "seed": seed, "id": sample["id"],
                                "family": sample["family"], "y_uW": sample["y"], "prediction_uW": float(value)})
    for fit in selection["fits"]:
        group, count, seed = fit["group"], fit["augmentation_per_batch"], fit["seed"]
        assert sha(fit["checkpoint_path"]) == fit["checkpoint_sha256"]
        if count == 8:
            records = {r["id"]: r for r in original if r["group"] == group and r["model"] == "PinGNN" and int(r["seed"]) == seed}
            assert set(records) == set(ids)
            values = np.asarray([float(records[s]["prediction_uW"]) for s in ids])
        else:
            checkpoint = torch.load(fit["checkpoint_path"], map_location="cpu", weights_only=False)
            cfg = checkpoint["config"]
            assert checkpoint["label_unit"] == "uW"
            model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
            model.load_state_dict(checkpoint["model"])
            values = predict(model, test, checkpoint["scalers"], checkpoint["ymean"], checkpoint["ystd"])
        add(group, "PinGNN", count, seed, values, fit["validation_MAE_uW"])
    for group in GROUPS:
        for count in COUNTS:
            for name in ("SimpleRidge", "CellCountRidge"):
                estimator = weighted_ridge(base, groups[group], count, name == "CellCountRidge")
                vm = next(r["validation_MAE_uW"] for r in selection["grid"] if r["group"] == group and r["model"] == name and r["augmentation_per_batch"] == count)
                add(group, name, count, -1, estimator(test), vm)
    write_csv(OUT / "per_seed.csv", details)
    write_csv(OUT / "test_predictions.csv", predictions)
    chosen = {(r["group"], r["model"]): r["augmentation_per_batch"] for r in selection["selected"]}
    summary = []
    for group in GROUPS:
        for name in ("PinGNN", "SimpleRidge", "CellCountRidge"):
            for count in COUNTS:
                part = [r for r in details if r["group"] == group and r["model"] == name and r["augmentation_per_batch"] == count]
                values = np.asarray([r["MAE_uW"] for r in part])
                summary.append({"group": group, "model": name, "augmentation_per_batch": count,
                                "augmentation_percent": count * 100 / 16, "MAE_uW_mean": float(values.mean()),
                                "MAE_uW_seed_SD": float(values.std(ddof=1)) if len(part) > 1 else 0.,
                                "mean_validation_MAE_uW": float(np.mean([r["validation_MAE_uW"] for r in part])),
                                "selected_on_validation": count == chosen[group, name]})
    write_csv(OUT / "summary.csv", summary)
    def old_errors(group):
        arrays = []
        for seed in SEEDS:
            records = {r["id"]: r for r in original if r["group"] == group and r["model"] == "PinGNN" and int(r["seed"]) == seed}
            assert set(records) == set(ids)
            arrays.append([abs(float(records[s]["prediction_uW"]) - float(records[s]["y_uW"])) for s in ids])
        return np.asarray(arrays)
    names = sorted(set(families))
    indices = [np.flatnonzero(np.asarray(families) == f) for f in names]
    counts = np.asarray([len(ix) for ix in indices])
    draws = np.random.default_rng(20261028).integers(0, len(names), size=(5000, len(names)))
    def comparison(ours, other, name, count):
        delta = ours.mean(0) - other.mean(0)
        sums = np.asarray([delta[ix].sum() for ix in indices])
        boot = sums[draws].sum(1) / counts[draws].sum(1)
        low, high = np.quantile(boot, [.025, .975])
        return {"control": name, "ELDA_augmentation_percent": count * 100 / 16,
                "ELDA_MAE_uW": float(ours.mean()), "control_MAE_uW": float(other.mean()),
                "ELDA_minus_control_uW": float(delta.mean()), "MAE_reduction_percent": float(-100 * delta.mean() / other.mean()),
                "family_CI95_low_uW": float(low), "family_CI95_high_uW": float(high),
                "improved_seeds": int((ours.mean(1) < other.mean(1)).sum())}
    def error_array(group, count):
        return np.asarray([errors[group, "PinGNN", count, seed] for seed in SEEDS])
    count = chosen["elda_stitch", "PinGNN"]
    ours = error_array("elda_stitch", count)
    controls = {"real_only": old_errors("real_only"),
                "validation_selected_frequency": error_array("frequency_stitch", chosen["frequency_stitch", "PinGNN"]),
                "validation_selected_real_stitch": error_array("real_stitch", chosen["real_stitch", "PinGNN"]),
                "original_50percent_ELDA": error_array("elda_stitch", 8), "extra_real": old_errors("extra_real")}
    comparisons = [comparison(ours, other, name, count) for name, other in controls.items()]
    write_csv(OUT / "paired_comparisons.csv", comparisons)
    same_ratio = []
    for count in COUNTS:
        ours_at_count = error_array("elda_stitch", count)
        for name, other in (("real_only", old_errors("real_only")), ("frequency_stitch", error_array("frequency_stitch", count)),
                            ("real_stitch", error_array("real_stitch", count))):
            same_ratio.append(comparison(ours_at_count, other, name, count))
    write_csv(OUT / "same_ratio_comparisons.csv", same_ratio)
    best_mean = min((r for r in summary if r["group"] == "elda_stitch" and r["model"] == "PinGNN"), key=lambda r: r["MAE_uW_mean"])
    best_seed = min((r for r in details if r["group"] == "elda_stitch" and r["model"] == "PinGNN"), key=lambda r: r["MAE_uW"])
    write(OUT / "observed_best.json", {"scope": "Descriptive test minima only; do not substitute for validation selection or generalization estimates.",
          "best_three_seed_mean": best_mean, "best_single_seed": best_seed})
    checks = {"GNN_fits": 36, "new_GNN_fits": 27, "reused_50percent_fits": 9, "GNN_prediction_rows": sum(r["model"] == "PinGNN" for r in predictions),
              "all_prediction_rows": len(predictions), "test_samples": len(ids), "test_families": len(names), "unit": "uW",
              "validation_selection_unchanged": sha(OUT / "validation_selection.json") == selection_sha,
              "selection_saved_before_new_test_scores": (OUT / "validation_selection.json").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns,
              "scope": read(OUT / "frozen_protocol.json")["bootstrap"]["scope"]}
    assert checks["GNN_prediction_rows"] == 9216 and checks["all_prediction_rows"] == 15360
    assert checks["validation_selection_unchanged"] and checks["selection_saved_before_new_test_scores"]
    check_sources()
    write(OUT / "integrity_checks.json", checks)
    plot(summary)
    status("complete", new_fits=27, grid_fits=36)
    print({"selected_GNNs": [r for r in selection["selected"] if r["model"] == "PinGNN"], "comparisons": comparisons}, flush=True)


def plot(summary):
    import csv
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    with (ROOT / "summary.csv").open(newline="") as handle:
        real_only = next(float(r["MAE_uW_mean"]) for r in csv.DictReader(handle) if r["group"] == "real_only" and r["model"] == "PinGNN")
    for ax, group, title in zip(axes, GROUPS, ("ELDA", "Frequency", "Real stitching")):
        rows = [r for r in summary if r["group"] == group and r["model"] == "PinGNN"]
        xs = np.asarray([r["augmentation_percent"] for r in rows])
        ax.errorbar(xs, [r["MAE_uW_mean"] for r in rows], yerr=[r["MAE_uW_seed_SD"] for r in rows], marker="o", capsize=3)
        for r in rows:
            if r["selected_on_validation"]:
                ax.scatter(r["augmentation_percent"], r["MAE_uW_mean"], marker="*", s=180, color="#e49821", zorder=5)
        ax.axhline(real_only, color="#777777", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Augmented fraction of batch (%)")
        ax.set_xticks([12.5, 25, 50, 75])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Real held-out test MAE (µW)")
    fig.suptitle("Exploratory dynamic-power mixtures; equal search budgets")
    fig.text(.5, .015, "3 seeds; error bars: seed SD. Stars: validation choice. Dashed: real-only. Full grid retained.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .92))
    fig.savefig(OUT / "power_augmentation_mix.pdf")
    fig.savefig(OUT / "power_augmentation_mix.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("freeze", "run", "select", "evaluate"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.command == "freeze":
        freeze()
    if args.command == "run":
        run(args.workers)
    if args.command == "select":
        select()
    if args.command == "evaluate":
        evaluate()


if __name__ == "__main__":
    main()
