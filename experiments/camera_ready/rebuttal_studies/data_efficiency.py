"""Data-efficiency study: downstream error vs. number of real training circuits.

Repeats the unstitched (graph-level) and pin-level protocols at several real budgets,
with the same labels, predictor, mixing grid (25/50/75%), validation-based selection,
seeds and held-out test set. Budget 64 must reproduce the published results exactly.
No generator calls.
"""
from __future__ import annotations

import argparse
import datetime
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from audit_frozen import HERE, read, sha, write, write_csv
from build_downstream import load_jsonl, load_specs

OUT = HERE / "run_20261102_data_efficiency"
GRAPH_SOURCE = HERE / "run_20261030_unstitched"
PIN_SOURCE = HERE / "run_20261030_pin_timing"
GROUPS = ("real_only", "frequency_single", "elda_single", "extra_real")
TASKS = ("node_arrival_ps", "placed_arrival_ps", "internal_hpwl_um", "placed_dynamic_power_uW", "toggle_pp")
BUDGETS = (32, 64, 128, 256)
REAL_ONLY_EXTRA_BUDGETS = (512,)  # real-only reference to translate gains into real-circuit equivalents
SEEDS = (0, 1, 2)
COUNTS = (4, 8, 12)
TIES = {8: 0, 4: 1, 12: 2, 0: 0}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def freeze():
    OUT.mkdir(exist_ok=True)
    protocol = {
        "name": "ELDA downstream data-efficiency study", "client_date": "2026-11-02", "exploratory": True,
        "prior_observation": "Budget-64 outcomes of the unstitched and pin-level studies were observed; no other budgets observed at freeze.",
        "tasks": list(TASKS), "budgets": list(BUDGETS), "real_only_extra_budgets": list(REAL_ONLY_EXTRA_BUDGETS),
        "groups": list(GROUPS), "augmentation_per_batch_grid": list(COUNTS), "seeds": list(SEEDS),
        "predictor": read(GRAPH_SOURCE / "frozen_protocol.json")["predictor"],
        "selection": "Per task, budget and group: augmentation ratio with lowest mean real-validation MAE over seeds, before test scoring.",
        "real_subsets": "First R circuits of the id-sorted real training split (nested across budgets); extra_real drawn from beyond index 256.",
        "source_sha256": {str(GRAPH_SOURCE / "dataset.jsonl"): sha(GRAPH_SOURCE / "dataset.jsonl"),
                          str(PIN_SOURCE / "dataset.jsonl"): sha(PIN_SOURCE / "dataset.jsonl")},
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == protocol, "Frozen protocol mismatch"
    else:
        write(target, {**protocol, "created_utc": now()})


def data(task, budget):
    import torch
    from train_downstream import select_unique_extra, tensors_from_rows
    pin = task == "node_arrival_ps"
    rows = load_jsonl((PIN_SOURCE if pin else GRAPH_SOURCE) / "dataset.jsonl")
    key = "placed_arrival_ps" if pin else task
    items, cells, pins = tensors_from_rows([{**r, "max_arrival_ns": r[key]} for r in rows], load_specs())
    if pin:
        for item, row in zip(items, rows):
            item["node_y"] = torch.tensor([v if v is not None else 0. for v in row["node_arrival_ps"]], dtype=torch.float32)
            item["node_mask"] = torch.tensor([v is not None for v in row["node_arrival_ps"]])
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    assert len(real) == 765 and len(val) == 192 and len(test) == 256
    groups = {g: ([] if g == "real_only" else select_unique_extra(real) if g == "extra_real"
                  else [r for r in items if r["source"] == g]) for g in GROUPS}
    return cells, pins, real[:budget], val, test, groups


def targets(items, pin):
    import torch
    if pin:
        return torch.cat([r["node_y"] for r in items]), torch.cat([r["node_mask"] for r in items])
    y = torch.tensor([r["y"] for r in items], dtype=torch.float32)
    return y, torch.ones_like(y, dtype=torch.bool)


def model_for(task, cells, pins, config):
    if task == "node_arrival_ps":
        from pin_timing_downstream import node_model
        return node_model(cells, pins, config)
    from train_downstream import Predictor
    return Predictor(cells, pins, config["hidden"], config["layers"])


def predict(model, items, scalers, ymean, ystd):
    import torch
    from train_downstream import pack
    model.eval()
    with torch.no_grad():
        return torch.cat([model(pack(items[i:i + 32], *scalers)) * ystd + ymean for i in range(0, len(items), 32)])


def fit_job(task, budget, group, count, seed):
    import numpy as np
    import torch
    from torch import nn
    from train_downstream import pack
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    output = OUT / "training" / task / f"R{budget}_{group}_aug{count}_seed{seed}.pt"
    if output.with_suffix(".metadata.json").exists():
        return read(output.with_suffix(".metadata.json"))
    pin = task == "node_arrival_ps"
    cells, pins, base, val, _, groups = data(task, budget)
    config = read(OUT / "frozen_protocol.json")["predictor"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.cat([r["numeric"] for r in base])
    g = torch.stack([r["globals"] for r in base])
    scalers = (x.mean(0), x.std(0, unbiased=False).clamp(min=.1), g.mean(0), g.std(0, unbiased=False).clamp(min=.1))
    if pin:  # same numerics as pin_timing_downstream.fit_job
        by, bm = targets(base, pin)
        ymean, ystd = float(by[bm].mean()), max(float(by[bm].std()), .01)
        vy, vm = targets(val, pin)
    else:  # same numerics as placement_downstream.fit_job
        from train_downstream import predict as graph_predict
        ymean = float(np.mean([r["y"] for r in base]))
        ystd = max(float(np.std([r["y"] for r in base])), .01)
        validation_y = np.asarray([r["y"] for r in val])
    model = model_for(task, len(cells), len(pins), config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    best, best_step, best_state = float("inf"), 0, None
    begin = time.monotonic()
    for step in range(1, config["max_steps"] + 1):
        model.train()
        chosen = rng.choices(base, k=16 - count) + (rng.choices(groups[group], k=count) if count else [])
        if pin:
            ty, tm = targets(chosen, pin)
            loss = nn.functional.mse_loss(model(pack(chosen, *scalers))[tm], (ty[tm] - ymean) / ystd)
        else:
            loss = nn.functional.mse_loss(model(pack(chosen, *scalers)), torch.tensor([(r["y"] - ymean) / ystd for r in chosen]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % config["validation_interval"] == 0 or step == config["max_steps"]:
            if pin:
                mae = float((predict(model, val, scalers, ymean, ystd)[vm] - vy[vm]).abs().mean())
            else:
                mae = float(np.abs(graph_predict(model, val, scalers, ymean, ystd) - validation_y).mean())
            if mae < best:
                best, best_step = mae, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "scalers": scalers, "ymean": ymean, "ystd": ystd, "best_step": best_step}, output)
    obj = {"task": task, "budget": budget, "group": group, "augmentation_per_batch": count, "seed": seed,
           "validation_MAE": best, "selected_step": best_step, "training_seconds": time.monotonic() - begin,
           "checkpoint_sha256": sha(output)}
    write(output.with_suffix(".metadata.json"), obj)
    return obj


def plan():
    jobs = []
    for task in TASKS:
        for budget in BUDGETS + REAL_ONLY_EXTRA_BUDGETS:
            for group in (GROUPS if budget in BUDGETS else ("real_only",)):
                for count in ((0,) if group == "real_only" else COUNTS):
                    jobs += [(task, budget, group, count, s) for s in SEEDS]
    return jobs


def fit_all(workers):
    freeze()
    jobs = plan()
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fit_job, *job) for job in jobs]):
            records.append(future.result())
            if len(records) % 50 == 0:
                write(OUT / "STATUS.json", {"stage": "training", "completed": len(records), "planned": len(jobs), "updated_utc": now()})
    selected = []
    for task in TASKS:
        for budget in BUDGETS + REAL_ONLY_EXTRA_BUDGETS:
            for group in (GROUPS if budget in BUDGETS else ("real_only",)):
                options = []
                for count in ((0,) if group == "real_only" else COUNTS):
                    part = [r for r in records if (r["task"], r["budget"], r["group"], r["augmentation_per_batch"]) == (task, budget, group, count)]
                    options.append({"task": task, "budget": budget, "group": group, "augmentation_per_batch": count,
                                    "validation_MAE": sum(r["validation_MAE"] for r in part) / len(part)})
                selected.append(min(options, key=lambda r: (r["validation_MAE"], TIES[r["augmentation_per_batch"]])))
    write(OUT / "validation_selection.json", {"created_utc": now(), "fits": len(records), "selected": selected,
                                              "selection_frozen_before_test_scoring": True})


def evaluate():
    import numpy as np
    import torch
    torch.set_num_threads(4)
    config = read(OUT / "frozen_protocol.json")["predictor"]
    per_seed, summary = [], []
    cache = {}
    for choice in read(OUT / "validation_selection.json")["selected"]:
        task, budget, group, count = choice["task"], choice["budget"], choice["group"], choice["augmentation_per_batch"]
        pin = task == "node_arrival_ps"
        if task not in cache:
            cells, pins, _, _, test, _ = data(task, 64)
            cache[task] = (cells, pins, test, targets(test, pin))
        cells, pins, test, (ty, tm) = cache[task]
        y = ty[tm].numpy() if pin else np.asarray([r["y"] for r in test])
        maes, r2s = [], []
        for seed in SEEDS:
            obj = torch.load(OUT / "training" / task / f"R{budget}_{group}_aug{count}_seed{seed}.pt", map_location="cpu", weights_only=False)
            model = model_for(task, len(cells), len(pins), config)
            model.load_state_dict(obj["model"])
            if pin:
                p = predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])[tm].numpy()
            else:
                from train_downstream import predict as graph_predict
                p = graph_predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])
            maes.append(float(np.abs(p - y).mean()))
            r2s.append(float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)))
            per_seed.append({"task": task, "budget": budget, "group": group, "seed": seed, "MAE": maes[-1], "R2": r2s[-1]})
        summary.append({"task": task, "budget": budget, "group": group, "augmentation_percent": count * 100 / 16,
                        "MAE_mean": float(np.mean(maes)), "MAE_seed_SD": float(np.std(maes, ddof=1)),
                        "R2_mean": float(np.mean(r2s)), "R2_seed_SD": float(np.std(r2s, ddof=1))})
    write_csv(OUT / "per_seed.csv", per_seed)
    write_csv(OUT / "summary.csv", summary)
    write(OUT / "STATUS.json", {"stage": "complete", "updated_utc": now()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("fit", "evaluate", "run"))
    p.add_argument("--workers", type=int, default=56)
    args = p.parse_args()
    if args.command in ("fit", "run"):
        fit_all(args.workers)
    if args.command in ("evaluate", "run"):
        evaluate()


if __name__ == "__main__":
    main()
