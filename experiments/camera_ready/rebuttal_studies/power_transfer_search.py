"""Fixed-budget synthetic pretraining followed by real-only fine-tuning."""
from __future__ import annotations

import argparse
import csv
import datetime
import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write, write_csv
from power_downstream import OUT as ROOT, data, rename_units

OUT = ROOT / "transfer_search"
GROUPS = ("elda_stitch", "frequency_stitch", "real_stitch")
STAGES = (1250, 2500, 3750)
SEEDS = (0, 1, 2)


def status(stage, **kw):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), **kw})


def freeze():
    OUT.mkdir(exist_ok=True)
    paths = (ROOT / "dataset.jsonl", ROOT / "frozen_protocol.json", ROOT / "test_predictions.csv", ROOT / "summary.csv",
             HERE / "train_downstream.py", HERE / "power_downstream.py", Path(__file__))
    obj = {"name": "Exploratory fixed-budget power pretraining/finetuning", "client_date": "2026-10-27",
           "prior_results": "Both negative power mixing studies observed. Activity study started but no activity test outcomes observed at this freeze.",
           "hypothesis": "A separate real-only finetuning phase may adapt representations to the real distribution better than persistent mixed batches.",
           "groups": list(GROUPS), "pretraining_updates": list(STAGES), "total_updates": 5000, "seeds": list(SEEDS),
           "new_GNN_fits": 27, "parity": "Zero pretraining must exactly reproduce original real-only seed0 at5000 updates.",
           "schedule": "Batch16 all augmentation during pretraining; batch16 base64 real only during finetuning. All parameters trainable, AdamW state retained, no learning-rate changes.",
           "checkpoint": "Lowest real validation MAE at250-update intervals during finetuning only; log all finetuning checkpoints. Do not select a pure-pretraining checkpoint.",
           "selection": "One pretraining budget per source minimizing mean validation MAE across all3 seeds; ties prefer2500,1250,3750.",
           "fixed": "Exact existing power data, y in uW, real64 base, validation192/test256 and27 families, original81521-parameter predictor, normalization, optimizer and5000 total updates.",
           "test_policy": "Complete all27 fits and freeze validation choices before test scoring. Preserve all grid outcomes regardless of whether positive.",
           "bootstrap": {"replicates": 5000, "seed": 20261030, "unit": "held-out family", "delta": "ELDA minus control",
                         "scope": "Exploratory; conditional on fixed data/pools/seeds/validation choices. Does not correct adaptive study/task selection or multiple comparisons."},
           "limitations": ["Power is vectorless and pre-layout under fixed activity assumptions.", "Different available component diversity in ELDA/Frequency pools.",
                           "Original test families reused across earlier experiments; independent confirmation would be needed for stronger claims."],
           "source_sha256": {str(p): sha(p) for p in paths}}
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == obj
    else:
        write(target, {**obj, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})


def source_check():
    assert all(sha(p) == value for p, value in read(OUT / "frozen_protocol.json")["source_sha256"].items())


def fit_job(group, pretrain, seed, parity=False):
    import numpy as np
    import torch
    from torch import nn
    from train_downstream import Predictor, pack, predict
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _, _, cells, pins, base, val, _, groups = data()
    cfg = read(ROOT / "frozen_protocol.json")["predictor"]
    path = OUT / ("parity.pt" if parity else f"{group}_pre{pretrain}_seed{seed}.pt")
    meta_path = path.with_suffix(".metadata.json")
    if meta_path.exists():
        meta = read(meta_path)
        assert meta["checkpoint_sha256"] == sha(path) and meta["protocol_sha256"] == sha(OUT / "frozen_protocol.json")
        return meta
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.cat([r["numeric"] for r in base])
    glob = torch.stack([r["globals"] for r in base])
    scalers = (x.mean(0), x.std(0, unbiased=False).clamp(min=.1), glob.mean(0), glob.std(0, unbiased=False).clamp(min=.1))
    ymean = float(np.mean([r["y"] for r in base]))
    ystd = max(float(np.std([r["y"] for r in base])), .01)
    model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    yval = np.asarray([r["y"] for r in val])
    best, best_step, best_state, trace = float("inf"), 0, None, []
    started = time.monotonic()
    for step in range(1, 5001):
        model.train()
        chosen = rng.choices(groups[group] if step <= pretrain else base, k=16)
        pred = model(pack(chosen, *scalers))
        target = torch.tensor([(r["y"] - ymean) / ystd for r in chosen])
        loss = nn.functional.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step > pretrain and step % 250 == 0:
            values = predict(model, val, scalers, ymean, ystd)
            mae = float(np.abs(values - yval).mean())
            trace.append({"step": step, "stage": "real_finetuning", "validation_MAE_uW": mae, "seconds": time.monotonic() - started})
            if mae < best:
                best, best_step = mae, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save({"model": best_state, "scalers": scalers, "ymean": ymean, "ystd": ystd, "config": cfg, "seed": seed,
                "pretraining_updates": pretrain, "best_step": best_step, "label_unit": "uW"}, path)
    write(path.with_suffix(".trace.json"), trace)
    meta = {"group": group, "pretraining_updates": pretrain, "finetuning_updates": 5000 - pretrain,
            "seed": seed, "validation_MAE_uW": best, "selected_step": best_step,
            "training_seconds": time.monotonic() - started, "parameter_count": sum(p.numel() for p in model.parameters()),
            "checkpoint_path": str(path), "checkpoint_sha256": sha(path), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    assert meta["parameter_count"] == 81521
    write(meta_path, meta)
    return meta


def parity(meta):
    import torch
    torch.set_num_threads(2)
    a = torch.load(ROOT / "training/R64_real_only_seed0.pt", map_location="cpu", weights_only=False)
    b = torch.load(OUT / "parity.pt", map_location="cpu", weights_only=False)
    original = read(ROOT / "training/R64_real_only_seed0.metadata.json")
    difference = max(float((a["model"][k] - b["model"][k]).abs().max()) for k in a["model"])
    obj = {"maximum_parameter_difference": difference, "validation_MAE_difference_uW": abs(meta["validation_MAE_uW"] - original["validation_MAE_uW"]),
           "same_selected_step": a["best_step"] == b["best_step"]}
    write(OUT / "parity_check.json", obj)
    assert difference < 1e-7 and obj["validation_MAE_difference_uW"] < 1e-10 and obj["same_selected_step"]


def run(workers):
    freeze()
    status("parity")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        parity(pool.submit(fit_job, "real_only", 0, 0, True).result())
        futures = [pool.submit(fit_job, g, n, s) for g in GROUPS for n in STAGES for s in SEEDS]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            status("training", completed=i, planned=27, last_fit={k: r[k] for k in ("group", "pretraining_updates", "seed", "validation_MAE_uW")})
            print({"completed": i, **r}, flush=True)
    select()


def select():
    source_check()
    fits = [read(OUT / f"{g}_pre{n}_seed{s}.metadata.json") for g in GROUPS for n in STAGES for s in SEEDS]
    grid = []
    for group in GROUPS:
        for n in STAGES:
            part = [r for r in fits if r["group"] == group and r["pretraining_updates"] == n]
            assert {r["seed"] for r in part} == set(SEEDS)
            grid.append({"group": group, "pretraining_updates": n, "finetuning_updates": 5000 - n,
                         "mean_validation_MAE_uW": sum(r["validation_MAE_uW"] for r in part) / 3})
    chosen = [min((r for r in grid if r["group"] == group), key=lambda r: (r["mean_validation_MAE_uW"], {2500: 0, 1250: 1, 3750: 2}[r["pretraining_updates"]])) for group in GROUPS]
    write(OUT / "validation_selection.json", {"all_27_fits_complete": True, "fits": fits, "grid": grid, "selected": chosen})
    status("validation_selected", fits=27)


def evaluate():
    import numpy as np
    import torch
    from train_downstream import Predictor, metrics, predict
    torch.set_num_threads(2)
    source_check()
    selection = read(OUT / "validation_selection.json")
    selection_sha = sha(OUT / "validation_selection.json")
    _, _, cells, pins, _, _, test, _ = data()
    y = np.asarray([r["y"] for r in test])
    families, ids = [r["family"] for r in test], [r["id"] for r in test]
    chosen = {r["group"]: r["pretraining_updates"] for r in selection["selected"]}
    errors, details, predictions = {}, [], []
    for fit in selection["fits"]:
        assert sha(fit["checkpoint_path"]) == fit["checkpoint_sha256"]
        obj = torch.load(fit["checkpoint_path"], map_location="cpu", weights_only=False)
        cfg = obj["config"]
        model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
        model.load_state_dict(obj["model"])
        values = predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])
        g, n, s = fit["group"], fit["pretraining_updates"], fit["seed"]
        errors[g, n, s] = np.abs(values - y)
        details.append({**fit, **rename_units(metrics(y, values, families))})
        for item, value in zip(test, values):
            predictions.append({"group": g, "pretraining_updates": n, "seed": s, "id": item["id"], "family": item["family"], "y_uW": item["y"], "prediction_uW": float(value)})
    write_csv(OUT / "per_seed.csv", details)
    write_csv(OUT / "test_predictions.csv", predictions)
    summary = []
    for g in GROUPS:
        for n in STAGES:
            values = np.asarray([errors[g, n, s].mean() for s in SEEDS])
            summary.append({"group": g, "pretraining_updates": n, "finetuning_updates": 5000 - n,
                            "MAE_uW_mean": float(values.mean()), "MAE_uW_seed_SD": float(values.std(ddof=1)),
                            "selected_on_validation": n == chosen[g]})
    write_csv(OUT / "summary.csv", summary)
    with (ROOT / "test_predictions.csv").open(newline="") as handle:
        original = list(csv.DictReader(handle))
    def original_errors(group):
        result = []
        for seed in SEEDS:
            records = {r["id"]: r for r in original if r["group"] == group and r["model"] == "PinGNN" and int(r["seed"]) == seed}
            assert set(records) == set(ids)
            result.append([abs(float(records[s]["prediction_uW"]) - float(records[s]["y_uW"])) for s in ids])
        return np.asarray(result)
    def transferred(group):
        return np.asarray([errors[group, chosen[group], seed] for seed in SEEDS])
    controls = {"real_only": original_errors("real_only"), "frequency_transfer": transferred("frequency_stitch"),
                "real_stitch_transfer": transferred("real_stitch"), "extra_real": original_errors("extra_real"),
                "original_50percent_ELDA_mix": original_errors("elda_stitch")}
    names = sorted(set(families))
    indices = [np.flatnonzero(np.asarray(families) == f) for f in names]
    sizes = np.asarray([len(ix) for ix in indices])
    draws = np.random.default_rng(20261030).integers(0, len(names), size=(5000, len(names)))
    ours = transferred("elda_stitch")
    comparisons = []
    for name, other in controls.items():
        delta = ours.mean(0) - other.mean(0)
        sums = np.asarray([delta[ix].sum() for ix in indices])
        boot = sums[draws].sum(1) / sizes[draws].sum(1)
        low, high = np.quantile(boot, [.025, .975])
        comparisons.append({"control": name, "ELDA_pretraining_updates": chosen["elda_stitch"], "ELDA_MAE_uW": float(ours.mean()),
                            "control_MAE_uW": float(other.mean()), "ELDA_minus_control_uW": float(delta.mean()),
                            "MAE_reduction_percent": float(-100 * delta.mean() / other.mean()), "family_CI95_low_uW": float(low),
                            "family_CI95_high_uW": float(high), "improved_seeds": int((ours.mean(1) < other.mean(1)).sum())})
    write_csv(OUT / "paired_comparisons.csv", comparisons)
    checks = {"GNN_fits": 27, "prediction_rows": len(predictions), "test_samples": len(test), "test_families": len(names),
              "unit": "uW", "validation_selection_unchanged": sha(OUT / "validation_selection.json") == selection_sha,
              "selection_saved_before_test_scores": (OUT / "validation_selection.json").stat().st_mtime_ns < (OUT / "test_predictions.csv").stat().st_mtime_ns}
    assert len(predictions) == 6912 and checks["validation_selection_unchanged"] and checks["selection_saved_before_test_scores"]
    source_check()
    write(OUT / "integrity_checks.json", checks)
    status("complete", fits=27)
    print({"selected": selection["selected"], "comparisons": comparisons}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("freeze", "run", "select", "evaluate"))
    p.add_argument("--workers", type=int, default=3)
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
