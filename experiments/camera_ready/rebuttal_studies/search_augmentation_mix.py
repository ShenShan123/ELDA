"""Exploratory validation-selected augmentation mix; equal ELDA/Frequency grid.

Keeps original data, architecture, optimizer and update budget. Existing 50%
fits are reused; 25% and 75% augmentation each receive all three seeds.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl, load_specs

ROOT = HERE / "run_20261025"
OUT = ROOT / "augmentation_mix_search"
GROUPS = ("elda_stitch", "frequency_stitch")
FRACTIONS = (25, 50, 75)
BUDGETS = (64, 256)
SEEDS = (0, 1, 2)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze():
    OUT.mkdir(exist_ok=True)
    protocol = {
        "exploratory_after_observing_primary_test_results": True,
        "purpose": "Estimate the attainable performance of a validation-selected augmentation mix, not search test scores for a winning run",
        "groups": list(GROUPS), "augmentation_percent_of_batch": list(FRACTIONS),
        "real_budgets": list(BUDGETS), "predictor_seeds": list(SEEDS),
        "new_GNN_fits": 24, "reused_50_percent_GNN_fits": 12,
        "parity_fit": "R64 ELDA seed0 at 50%; must reproduce archived validation selection and checkpoint before new search",
        "fixed": "Same base sets, original augmentation datasets (N256), real validation/test, predictor, normalizers, 5000 updates, batch16, optimizer and checkpoint selection",
        "selection": "For each method and real budget, choose ONE ratio minimizing mean validation MAE over all 3 seeds; ties prefer 50, then 25, then 75. Freeze selections before new test evaluation.",
        "test_reporting": "Retain all 36 ratio/budget/method/seed results, selected settings and test-oracle best settings separately; never substitute the oracle for validation selection",
        "scope": "Exploratory within fixed datasets/pools; no generator retraining/sampling, no new netlist construction, no independent final confirmation set",
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (
            ROOT / "dataset/dataset.jsonl", ROOT / "dataset/frozen_protocol.json",
            ROOT / "training/downstream_results.csv", ROOT / "training/test_predictions.csv")},
        "training_script_sha256": sha(HERE / "train_downstream.py"),
        "search_script_sha256": sha(Path(__file__)),
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        previous = read(target)
        assert {k: v for k, v in previous.items() if k != "created_utc"} == protocol
    else:
        protocol["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write(target, protocol)
    return read(target)


def data():
    from train_downstream import tensors_from_rows
    items, cells, pins = tensors_from_rows(load_jsonl(ROOT / "dataset/dataset.jsonl"), load_specs())
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    return items, cells, pins, real, val, test


def fit_job(budget, group, percent, seed, parity=False):
    import numpy as np
    import torch
    from torch import nn
    from train_downstream import Predictor, pack, predict
    torch.set_num_threads(2)
    items, cells, pins, real, validation, _ = data()
    base = real[:budget]
    aug = [r for r in items if r["source"] == group]
    assert len(base) == budget and len(aug) == 256
    config = read(ROOT / "dataset/frozen_protocol.json")["predictor"]
    naug = config["batch_size"] * percent // 100
    nbase = config["batch_size"] - naug
    assert naug * 100 == config["batch_size"] * percent
    output = OUT / ("parity.pt" if parity else f"R{budget}_{group}_aug{percent}_seed{seed}.pt")
    metadata_path = output.with_suffix(".metadata.json")
    if metadata_path.exists():
        return read(metadata_path)
    # Same fitting loop as the archived fit_gnn; only the batch split varies.
    # A 50% checkpoint parity replay guards this isolated adapter.
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.cat([r["numeric"] for r in base])
    g = torch.stack([r["globals"] for r in base])
    scalers = (x.mean(0), x.std(0, unbiased=False).clamp(min=.1), g.mean(0), g.std(0, unbiased=False).clamp(min=.1))
    ymean = float(np.mean([r["y"] for r in base]))
    ystd = max(float(np.std([r["y"] for r in base])), .01)
    model = Predictor(len(cells), len(pins), config["hidden"], config["layers"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    validation_y = np.asarray([r["y"] for r in validation])
    best, best_step, best_state, trace = float("inf"), 0, None, []
    begin = time.monotonic()
    for step in range(1, config["max_steps"] + 1):
        model.train()
        chosen = rng.choices(base, k=nbase)
        chosen += rng.choices(aug, k=naug)
        pred = model(pack(chosen, *scalers))
        target = torch.tensor([(r["y"] - ymean) / ystd for r in chosen])
        loss = torch.nn.functional.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % config["validation_interval"] == 0 or step == config["max_steps"]:
            vp = predict(model, validation, scalers, ymean, ystd)
            mae = float(np.abs(vp - validation_y).mean())
            trace.append({"step": step, "validation_MAE_ns": mae, "elapsed": time.monotonic() - begin})
            if mae < best:
                best, best_step = mae, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save({"model": best_state, "scalers": scalers, "ymean": ymean, "ystd": ystd,
                "best_step": best_step, "config": config, "seed": seed,
                "real_per_batch": nbase, "augmentation_per_batch": naug}, output)
    write(output.with_suffix(".trace.json"), trace)
    metadata = {"real_budget": budget, "group": group, "augmentation_percent": percent, "seed": seed,
                "validation_MAE_ns": best, "selected_step": best_step,
                "training_seconds": time.monotonic() - begin, "parameter_count": sum(p.numel() for p in model.parameters()),
                "checkpoint_path": str(output), "real_per_batch": nbase, "augmentation_per_batch": naug}
    write(metadata_path, metadata)
    return metadata


def check_parity(metadata):
    import torch
    old = torch.load(ROOT / "training/R64_elda_stitch_seed0.pt", map_location="cpu", weights_only=False)
    new = torch.load(OUT / "parity.pt", map_location="cpu", weights_only=False)
    difference = max(float((old["model"][name] - new["model"][name]).abs().max()) for name in old["model"])
    prior = next(r for r in read_csv(ROOT / "training/downstream_results.csv")
                 if r["model"] == "PinGNN" and r["group"] == "elda_stitch" and r["real_budget"] == "64" and r["seed"] == "0")
    validation_difference = abs(metadata["validation_MAE_ns"] - float(prior["validation_MAE_ns"]))
    result = {"maximum_parameter_difference": difference, "validation_MAE_difference_ns": validation_difference,
              "same_selected_step": old["best_step"] == new["best_step"]}
    write(OUT / "parity_check.json", result)
    assert difference < 1e-7 and validation_difference < 1e-10 and result["same_selected_step"], result
    print("50% adapter parity verified against original checkpoint.", flush=True)


def run():
    freeze()
    # Spawn avoids forking a process that has already initialized torch threads.
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn")) as executor:
        check_parity(executor.submit(fit_job, 64, "elda_stitch", 50, 0, True).result())
        futures = [executor.submit(fit_job, b, g, p, s)
                   for b in BUDGETS for g in GROUPS for p in (25, 75) for s in SEEDS]
        for future in as_completed(futures):
            r = future.result()
            print({k: r[k] for k in ("real_budget", "group", "augmentation_percent", "seed", "validation_MAE_ns")}, flush=True)
    # Only validation quantities are used to choose a ratio.
    records = []
    for row in read_csv(ROOT / "training/downstream_results.csv"):
        if row["model"] == "PinGNN" and row["group"] in GROUPS:
            records.append({"real_budget": int(row["real_budget"]), "group": row["group"],
                            "augmentation_percent": 50, "seed": int(row["seed"]),
                            "validation_MAE_ns": float(row["validation_MAE_ns"]),
                            "selected_step": int(row["selected_step"]), "checkpoint_path": row["checkpoint_path"]})
    for path in sorted(OUT.glob("R*.metadata.json")):
        records.append(read(path))
    assert len(records) == 36
    grid, selected = [], []
    for b in BUDGETS:
        for g in GROUPS:
            options = []
            for p in FRACTIONS:
                subset = [r for r in records if (r["real_budget"], r["group"], r["augmentation_percent"]) == (b, g, p)]
                assert len(subset) == 3 and {r["seed"] for r in subset} == set(SEEDS)
                options.append({"real_budget": b, "group": g, "augmentation_percent": p,
                                "mean_validation_MAE_ns": sum(r["validation_MAE_ns"] for r in subset) / 3})
            grid.extend(options)
            selected.append(min(options, key=lambda r: (r["mean_validation_MAE_ns"], {50: 0, 25: 1, 75: 2}[r["augmentation_percent"]])))
    write(OUT / "validation_selection.json", {"selection_metric": "mean validation MAE across all three seeds",
          "frozen_before_new_test_evaluation": True, "selected": selected, "grid": grid, "fits": records})
    print("All 24 new fits complete; validation selections saved. Run summarize for test results.", flush=True)


def summarize():
    import numpy as np
    import torch
    from train_downstream import Predictor, metrics, predict
    torch.set_num_threads(2)
    protocol = read(OUT / "frozen_protocol.json")
    for name, expected in protocol["source_sha256"].items():
        assert sha(ROOT / name) == expected
    assert sha(HERE / "train_downstream.py") == protocol["training_script_sha256"]
    selection = read(OUT / "validation_selection.json")
    selection_sha = sha(OUT / "validation_selection.json")
    _, cells, pins, _, _, test = data()
    ids = [r["id"] for r in test]
    y = np.asarray([r["y"] for r in test])
    families = [r["family"] for r in test]
    prior = read_csv(ROOT / "training/test_predictions.csv")
    details, predictions, errors = [], [], {}
    for fit in selection["fits"]:
        b, g, p, s = (fit[k] for k in ("real_budget", "group", "augmentation_percent", "seed"))
        if p == 50:
            source = {r["id"]: r for r in prior if r["model"] == "PinGNN" and int(r["real_budget"]) == b
                      and r["group"] == g and int(r["seed"]) == s}
            assert set(source) == set(ids)
            pred = np.asarray([float(source[sid]["prediction_ns"]) for sid in ids])
        else:
            checkpoint = torch.load(fit["checkpoint_path"], map_location="cpu", weights_only=False)
            cfg = checkpoint["config"]
            model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
            model.load_state_dict(checkpoint["model"])
            pred = predict(model, test, checkpoint["scalers"], checkpoint["ymean"], checkpoint["ystd"])
        key = (b, g, p, s)
        assert key not in errors
        errors[key] = np.abs(y - pred) * 1000
        details.append({"real_budget": b, "group": g, "augmentation_percent": p, "seed": s,
                        "validation_MAE_ps": fit["validation_MAE_ns"] * 1000,
                        "selected_step": fit["selected_step"], **metrics(y, pred, families)})
        for sid, family, label, value in zip(ids, families, y, pred):
            predictions.append({"real_budget": b, "group": g, "augmentation_percent": p, "seed": s,
                                "id": sid, "family": family, "y_ns": label, "prediction_ns": value})
    summaries = []
    chosen = {(r["real_budget"], r["group"]): r["augmentation_percent"] for r in selection["selected"]}
    for b in BUDGETS:
        for g in GROUPS:
            for p in FRACTIONS:
                e = np.asarray([errors[b, g, p, s].mean() for s in SEEDS])
                summaries.append({"real_budget": b, "group": g, "augmentation_percent": p,
                    "MAE_ps_mean": float(e.mean()), "MAE_ps_seed_SD": float(e.std(ddof=1)),
                    "mean_validation_MAE_ps": next(r["mean_validation_MAE_ns"] * 1000 for r in selection["grid"]
                        if (r["real_budget"], r["group"], r["augmentation_percent"]) == (b, g, p)),
                    "selected_on_validation": p == chosen[b, g]})
    names = sorted(set(families))
    indices = [np.flatnonzero(np.asarray(families) == name) for name in names]
    counts = np.asarray([len(ix) for ix in indices])
    draws = np.random.default_rng(20261031).integers(0, len(names), size=(5000, len(names)))
    comparisons = []
    for b in BUDGETS:
        ours = np.asarray([errors[b, "elda_stitch", chosen[b, "elda_stitch"], s] for s in SEEDS])
        real = {r["id"]: [] for r in test}
        for row in prior:
            if row["model"] == "PinGNN" and row["group"] == "real_only" and int(row["real_budget"]) == b:
                real[row["id"]].append(abs(float(row["y_ns"]) - float(row["prediction_ns"])) * 1000)
        controls = {
            "real_only": np.asarray([np.mean(real[sid]) for sid in ids]),
            "validation_selected_frequency": np.asarray([errors[b, "frequency_stitch", chosen[b, "frequency_stitch"], s] for s in SEEDS]).mean(0),
            "original_50percent_ELDA": np.asarray([errors[b, "elda_stitch", 50, s] for s in SEEDS]).mean(0),
        }
        for name, control in controls.items():
            delta = ours.mean(0) - control
            sums = np.asarray([delta[ix].sum() for ix in indices])
            boot = sums[draws].sum(1) / counts[draws].sum(1)
            low, high = np.quantile(boot, [.025, .975])
            comparisons.append({"real_budget": b, "control": name, "ELDA_augmentation_percent": chosen[b, "elda_stitch"],
                "ELDA_MAE_ps": float(ours.mean()), "control_MAE_ps": float(control.mean()),
                "ELDA_minus_control_ps": float(delta.mean()), "reduction_percent": float(-100 * delta.mean() / control.mean()),
                "family_CI95_low_ps": float(low), "family_CI95_high_ps": float(high)})
    oracles = [min([r for r in summaries if r["real_budget"] == b and r["group"] == g], key=lambda r: r["MAE_ps_mean"])
               for b in BUDGETS for g in GROUPS]
    result = {"protocol": protocol, "validation_selection_sha256": selection_sha,
              "summary": summaries, "per_seed": details, "comparisons": comparisons,
              "test_oracle_best_grid_points_for_description_only": oracles,
              "interval_scope": "Family-only bootstrap conditional on observed pools, validation selections and 3 seeds; exploratory, unadjusted; does not cover tuning or training-seed uncertainty"}
    write(OUT / "results.json", result)
    for name, rows in (("summary", summaries), ("per_seed", details), ("test_predictions", predictions), ("paired_comparisons", comparisons)):
        write_csv(OUT / f"{name}.csv", rows)
    assert sha(OUT / "validation_selection.json") == selection_sha
    print({"summary": summaries, "comparisons": comparisons})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "summarize"])
    args = parser.parse_args()
    {"run": run, "summarize": summarize}[args.action]()
