"""Finite validation-selected study of simulation-labeled output activity."""
from __future__ import annotations

import argparse
import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from activity_labels import OUT, data, freeze, label_all, quality, status
from audit_frozen import HERE, read, sha, write, write_csv
from power_mix_search import weighted_ridge

SOURCES = ("elda_stitch", "frequency_stitch", "real_stitch")
SEEDS = (0, 1, 2)
COUNTS = (4, 8, 12)
TIES = {8: 0, 4: 1, 12: 2, 0: 0}
JOBS = [(g, n, s) for g in SOURCES for n in COUNTS for s in SEEDS]
JOBS += [(g, n, s) for g, n in (("real_only", 0), ("extra_real", 8)) for s in SEEDS]


def source_check():
    p = read(OUT / "frozen_protocol.json")
    assert all(sha(path) == value for path, value in p["source_sha256"].items())
    assert sha(OUT / "nangate45_behavioral.v") == p["behavioral_library_sha256"]


def fraction_keys(obj):
    if isinstance(obj, dict):
        return {k.replace("_ns", "_fraction"): fraction_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fraction_keys(v) for v in obj]
    return obj


def fit_job(group, count, seed, parity=False):
    import numpy as np
    import torch
    from torch import nn
    from train_downstream import Predictor, pack, predict
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _, _, cells, pins, base, val, _, groups = data()
    config = read(OUT / "frozen_protocol.json")["predictor"]
    path = OUT / "training" / ("parity_new.pt" if parity else f"{group}_aug{count}_seed{seed}.pt")
    path.parent.mkdir(exist_ok=True)
    metadata_path = path.with_suffix(".metadata.json")
    if metadata_path.exists():
        obj = read(metadata_path)
        assert obj["checkpoint_sha256"] == sha(path) and obj["protocol_sha256"] == sha(OUT / "frozen_protocol.json")
        assert obj["dataset_sha256"] == sha(OUT / "dataset.jsonl")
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
    yval = np.asarray([r["y"] for r in val])
    best, best_step, best_state, trace = float("inf"), 0, None, []
    started = time.monotonic()
    steps = 500 if parity else config["max_steps"]
    for step in range(1, steps + 1):
        model.train()
        chosen = rng.choices(base, k=16 - count) + rng.choices(groups[group], k=count)
        pred = model(pack(chosen, *scalers))
        target = torch.tensor([(r["y"] - ymean) / ystd for r in chosen])
        loss = nn.functional.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % config["validation_interval"] == 0 or step == steps:
            vp = predict(model, val, scalers, ymean, ystd)
            mae = float(np.abs(vp - yval).mean())
            trace.append({"step": step, "validation_MAE_fraction": mae, "seconds": time.monotonic() - started})
            if mae < best:
                best, best_step = mae, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save({"model": best_state, "scalers": scalers, "ymean": ymean, "ystd": ystd, "best_step": best_step,
                "config": config, "seed": seed, "label_unit": "fraction", "target": "mean_PO_transition_fraction",
                "augmentation_per_batch": count}, path)
    write(path.with_suffix(".trace.json"), trace)
    meta = {"group": group, "model": "PinGNN", "seed": seed, "augmentation_per_batch": count,
            "augmentation_percent": count * 100 / 16, "validation_MAE_fraction": best, "selected_step": best_step,
            "training_seconds": time.monotonic() - started, "parameter_count": sum(p.numel() for p in model.parameters()),
            "checkpoint_path": str(path), "checkpoint_sha256": sha(path), "protocol_sha256": sha(OUT / "frozen_protocol.json"),
            "dataset_sha256": sha(OUT / "dataset.jsonl")}
    assert meta["parameter_count"] == 81521
    write(metadata_path, meta)
    return meta


def check_parity(meta):
    import torch
    from train_downstream import fit_gnn
    torch.set_num_threads(2)
    _, _, cells, pins, base, val, _, groups = data()
    cfg = read(OUT / "frozen_protocol.json")["predictor"]
    path = OUT / "training/parity_original.pt"
    fit = fit_gnn(base, groups["elda_stitch"], val, cfg, len(cells), len(pins), 0, path, max_steps=500)
    write(path.with_suffix(".trace.json"), fraction_keys(read(path.with_suffix(".trace.json"))))
    a = torch.load(path, map_location="cpu", weights_only=False)
    b = torch.load(OUT / "training/parity_new.pt", map_location="cpu", weights_only=False)
    difference = max(float((a["model"][k] - b["model"][k]).abs().max()) for k in a["model"])
    result = {"steps": 500, "maximum_parameter_difference": difference,
              "validation_MAE_difference_fraction": abs(fit[-1]["validation_MAE_ns"] - meta["validation_MAE_fraction"]),
              "same_selected_step": a["best_step"] == b["best_step"]}
    write(OUT / "parity_check.json", result)
    assert difference < 1e-7 and result["validation_MAE_difference_fraction"] < 1e-10 and result["same_selected_step"]


def ridge_fit(base, augmentation, count, counts_only):
    from train_downstream import fit_ridge
    if augmentation:
        return weighted_ridge(base, augmentation, count, counts_only)
    if counts_only:
        counted = lambda rs: [{**r, "simple": r["cell_counts"]} for r in rs]
        fit = fit_ridge(counted(base), [])
        return lambda rs: fit(counted(rs))
    return fit_ridge(base, [])


def select():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    source_check()
    _, _, _, _, base, val, _, groups = data()
    yval = np.asarray([r["y"] for r in val])
    fits = [read(OUT / "training" / f"{g}_aug{n}_seed{s}.metadata.json") for g, n, s in JOBS]
    assert len(fits) == 33
    grid = []
    for group in SOURCES + ("real_only", "extra_real"):
        for count in COUNTS if group in SOURCES else ((0,) if group == "real_only" else (8,)):
            part = [r for r in fits if r["group"] == group and r["augmentation_per_batch"] == count]
            assert {r["seed"] for r in part} == set(SEEDS)
            grid.append({"group": group, "model": "PinGNN", "augmentation_per_batch": count,
                         "augmentation_percent": count * 100 / 16,
                         "validation_MAE_fraction": sum(r["validation_MAE_fraction"] for r in part) / 3})
            for name in ("SimpleRidge", "CellCountRidge"):
                values = ridge_fit(base, groups[group], count, name == "CellCountRidge")(val)
                grid.append({"group": group, "model": name, "augmentation_per_batch": count,
                             "augmentation_percent": count * 100 / 16,
                             "validation_MAE_fraction": float(np.abs(values - yval).mean())})
    selected = []
    for group in SOURCES + ("real_only", "extra_real"):
        for name in ("PinGNN", "SimpleRidge", "CellCountRidge"):
            options = [r for r in grid if r["group"] == group and r["model"] == name]
            selected.append(min(options, key=lambda r: (r["validation_MAE_fraction"], TIES[r["augmentation_per_batch"]])))
    write(OUT / "validation_selection.json", {"all_33_GNN_fits_complete": True,
          "selection": "One ratio per source/model by real validation MAE; mean across all3 GNN seeds",
          "fits": fits, "grid": grid, "selected": selected, "dataset_sha256": sha(OUT / "dataset.jsonl")})
    status("validation_selected", fits=33)


def train(workers):
    source_check()
    status("parity")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        check_parity(pool.submit(fit_job, "elda_stitch", 8, 0, True).result())
        status("training", completed=0, planned=33)
        futures = [pool.submit(fit_job, g, n, s) for g, n, s in JOBS]
        for index, future in enumerate(as_completed(futures), 1):
            r = future.result()
            status("training", completed=index, planned=33, last_fit={k: r[k] for k in ("group", "augmentation_percent", "seed", "validation_MAE_fraction")})
            print({"activity_fits_complete": index, **r}, flush=True)
    select()


def evaluate():
    import numpy as np
    import torch
    from train_downstream import Predictor, metrics, predict
    torch.set_num_threads(2)
    source_check()
    selection = read(OUT / "validation_selection.json")
    selection_sha = sha(OUT / "validation_selection.json")
    assert selection["all_33_GNN_fits_complete"]
    rows, _, cells, pins, base, val, test, groups = data()
    y, families = np.asarray([r["y"] for r in test]), [r["family"] for r in test]
    errors, predictions, details = {}, [], []
    def add(g, m, n, s, values, vm):
        key = g, m, n, s
        assert key not in errors
        errors[key] = np.abs(values - y)
        details.append({"group": g, "model": m, "augmentation_per_batch": n, "augmentation_percent": n * 100 / 16,
                        "seed": s, "validation_MAE_fraction": vm, **fraction_keys(metrics(y, values, families))})
        for item, value in zip(test, values):
            predictions.append({"group": g, "model": m, "augmentation_per_batch": n, "augmentation_percent": n * 100 / 16,
                                "seed": s, "id": item["id"], "family": item["family"], "y_fraction": item["y"], "prediction_fraction": float(value)})
    for fit in selection["fits"]:
        assert sha(fit["checkpoint_path"]) == fit["checkpoint_sha256"]
        obj = torch.load(fit["checkpoint_path"], map_location="cpu", weights_only=False)
        assert obj["label_unit"] == "fraction"
        cfg = obj["config"]
        model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
        model.load_state_dict(obj["model"])
        values = predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])
        add(fit["group"], "PinGNN", fit["augmentation_per_batch"], fit["seed"], values, fit["validation_MAE_fraction"])
    for row in selection["grid"]:
        if row["model"] == "PinGNN":
            continue
        group, name, count = row["group"], row["model"], row["augmentation_per_batch"]
        values = ridge_fit(base, groups[group], count, name == "CellCountRidge")(test)
        add(group, name, count, -1, values, row["validation_MAE_fraction"])
    write_csv(OUT / "test_predictions.csv", predictions)
    write_csv(OUT / "per_seed.csv", details)
    selected = {(r["group"], r["model"]): r["augmentation_per_batch"] for r in selection["selected"]}
    summary = []
    for row in selection["grid"]:
        part = [r for r in details if (r["group"], r["model"], r["augmentation_per_batch"]) ==
                (row["group"], row["model"], row["augmentation_per_batch"])]
        values = np.asarray([r["MAE_fraction"] for r in part])
        summary.append({**row, "MAE_fraction_mean": float(values.mean()),
                        "MAE_fraction_seed_SD": float(values.std(ddof=1)) if len(part) > 1 else 0.,
                        "MAE_percentage_points_mean": float(values.mean() * 100),
                        "selected_on_validation": row["augmentation_per_batch"] == selected[row["group"], row["model"]]})
    write_csv(OUT / "summary.csv", summary)
    def error_array(group):
        count = selected[group, "PinGNN"]
        return np.asarray([errors[group, "PinGNN", count, seed] for seed in SEEDS])
    names = sorted(set(families))
    indices = [np.flatnonzero(np.asarray(families) == name) for name in names]
    sizes = np.asarray([len(ix) for ix in indices])
    draws = np.random.default_rng(20261029).integers(0, len(names), size=(5000, len(names)))
    ours = error_array("elda_stitch")
    comparisons = []
    for group in ("real_only", "frequency_stitch", "real_stitch", "extra_real"):
        other = error_array(group)
        delta = ours.mean(0) - other.mean(0)
        sums = np.asarray([delta[ix].sum() for ix in indices])
        boot = sums[draws].sum(1) / sizes[draws].sum(1)
        low, high = np.quantile(boot, [.025, .975])
        comparisons.append({"control": group, "ELDA_augmentation_percent": selected["elda_stitch", "PinGNN"] * 100 / 16,
                            "control_augmentation_percent": selected[group, "PinGNN"] * 100 / 16,
                            "ELDA_MAE_fraction": float(ours.mean()), "control_MAE_fraction": float(other.mean()),
                            "ELDA_minus_control_fraction": float(delta.mean()), "MAE_reduction_percent": float(-100 * delta.mean() / other.mean()),
                            "family_CI95_low_fraction": float(low), "family_CI95_high_fraction": float(high),
                            "improved_seeds": int((ours.mean(1) < other.mean(1)).sum())})
    write_csv(OUT / "paired_comparisons.csv", comparisons)
    distribution = []
    for source, split in sorted({(r["source"], r["split"]) for r in rows}):
        part = [r for r in rows if r["source"] == source and r["split"] == split]
        values = np.asarray([r["toggle_fraction"] for r in part])
        distribution.append({"source": source, "split": split, "n": len(part), "mean_toggle_fraction": float(values.mean()),
                             "min_toggle_fraction": float(values.min()), "max_toggle_fraction": float(values.max()),
                             "mean_observed_active_output_fraction": float(np.mean([r["observed_active_output_fraction"] for r in part]))})
    write_csv(OUT / "label_distributions.csv", distribution)
    checks = {"GNN_fits": 33, "Ridge_fits": 22, "prediction_sets": len(errors), "prediction_rows": len(predictions),
              "test_samples": len(test), "test_families": len(names), "unit": "fraction",
              "validation_selection_unchanged": sha(OUT / "validation_selection.json") == selection_sha,
              "selection_saved_before_test_scores": (OUT / "validation_selection.json").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns,
              "original_sources_unchanged": all(sha(p) == v for p, v in read(OUT / "frozen_protocol.json")["source_sha256"].items())}
    assert len(errors) == 55 and len(predictions) == 14080
    assert all(checks[k] for k in ("validation_selection_unchanged", "selection_saved_before_test_scores", "original_sources_unchanged"))
    write(OUT / "integrity_checks.json", checks)
    plot(summary)
    status("complete", GNN_fits=33, prediction_rows=len(predictions))
    print({"selected_GNNs": [r for r in summary if r["model"] == "PinGNN" and r["selected_on_validation"]],
           "comparisons": comparisons}, flush=True)


def plot(summary):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ("real_only", "real_stitch", "frequency_stitch", "elda_stitch", "extra_real")
    vals = {r["group"]: r for r in summary if r["model"] == "PinGNN" and r["selected_on_validation"]}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(np.arange(5), [vals[g]["MAE_fraction_mean"] * 100 for g in order],
           yerr=[vals[g]["MAE_fraction_seed_SD"] * 100 for g in order], capsize=4,
           color=["#89949f", "#89949f", "#89949f", "#2878b5", "#669a81"])
    ax.set_xticks(np.arange(5), ["Real only", "+ Real stitch", "+ Frequency", "+ ELDA", "+ Extra real"], rotation=20, ha="right")
    ax.set_ylabel("Real test activity MAE (percentage points)")
    ax.set_title("Simulation-labeled output switching activity; 64 real labels")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .02, "Validation-selected mixtures; 3 seeds, seed SD. 4,096 random vectors per circuit.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(OUT / "activity_mae.pdf")
    fig.savefig(OUT / "activity_mae.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "train", "select", "evaluate"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.command == "prepare":
        quality()
        freeze()
        label_all(8)
    if args.command == "train":
        train(args.workers)
    if args.command == "select":
        select()
    if args.command == "evaluate":
        evaluate()


if __name__ == "__main__":
    main()
