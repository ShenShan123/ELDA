"""Fixed five-pool activity follow-up; reuse circuits, retain every pool and seed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from activity_labels import OUT as ACT, now, simulate
from audit_frozen import HERE, read, sha, write, write_csv
from build_downstream import load_jsonl, load_specs
from repeat_pool_control import POOL_SEEDS, pool_dir

OUT = HERE / "run_20261027_activity_pool39"
CONF = HERE / "run_20261027_confirmation"
SEEDS = (0, 1, 2)
CONTROLS = ("real_only", "frequency_stitch", "real_stitch", "extra_real")


def status(stage, **kw):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **kw})


def freeze():
    OUT.mkdir(exist_ok=True)
    files = [ACT / "dataset.jsonl", ACT / "test_predictions.csv", ACT / "frozen_protocol.json",
             ACT / "nangate45_behavioral.v", CONF / "dataset.jsonl", CONF / "test_predictions.csv",
             HERE / "activity_labels.py", HERE / "train_downstream.py", Path(__file__)]
    files += [ACT / "training" / f"real_stitch_aug8_seed{s}.pt" for s in SEEDS]
    pools = []
    for seed in POOL_SEEDS:
        directory = pool_dir(seed)
        rows = load_jsonl(directory / "dataset.jsonl")
        audit = read(directory / "label_audit.json")
        protocol = read(directory / "protocol.json")
        assert len(rows) == 256 and len(protocol["selected"]) == 39
        assert 1 <= audit["unique_used_component_files"] <= 39
        files += [directory / "dataset.jsonl", directory / "protocol.json", directory / "label_audit.json"]
        files += [Path(r["netlist"]) for r in rows] + [Path(r["recipe"]) for r in rows]
        pools.append({"pool_seed": seed, "available_components": 39,
                      "used_components": audit["unique_used_component_files"], "netlists": 256})
    cfg = read(ACT / "frozen_protocol.json")["predictor"]
    protocol = {"purpose": "Common available subcircuit-pool cap, not a second learned architecture comparison",
        "exploratory": True, "previous_activity_results_known": True,
        "pools": pools, "pool_selection": "All five existing label-blind draws; no new pool selection",
        "new_generator_training_or_sampling": False, "new_stitching": False,
        "target": "mean PO transition fraction under 4096 IID Bernoulli(0.5) input vectors",
        "simulation": "Original Liberty-derived zero-delay behavioral model; Python XOR bit counts; reject X/Z",
        "label_seed": "first16hex SHA256(activity-pool39-v1:20261027:pool_seed:original_id)",
        "real_budget": 64, "augmentation_count_each": 256, "predictor": cfg,
        "predictor_seeds": list(SEEDS), "new_fits": 15, "augmentation_per_batch": 8,
        "checkpoint_selection": "Real validation MAE only, unchanged 250-step checkpoints; all 5000 updates",
        "test_policy": "Complete all 15 fits before test scoring; retain every pool and seed",
        "cohorts": {"original": "256 partitions,27 families", "previous_confirmation": "256 additional partitions,21 families;19 overlap original families"},
        "controls": "Reuse existing activity predictors/predictions; Frequency and real-stitch fixed50%, real-only0%, extra-real50%",
        "bootstrap": {"replicates": 5000, "seed": 20261032, "unit": "pool and test family", "interval": "95% exploratory, unadjusted"},
        "limitations": ["All cohorts previously evaluated; no new independent test claim.",
                        "Conditional on existing ELDA parent pool, fixed Frequency pool and three predictor seeds.",
                        "Equal available component count does not equalize cell/depth/function distributions or diversity.",
                        "No claim of prescribed functional correctness or physical power reduction."],
        "input_sha256": {str(p): sha(p) for p in files}}
    path = OUT / "frozen_protocol.json"
    if path.exists():
        assert {k: v for k, v in read(path).items() if k != "created_utc"} == protocol
    else:
        write(path, {**protocol, "created_utc": now()})
    status("protocol_frozen", pools=5, fits=15)


def check():
    p = read(OUT / "frozen_protocol.json")
    assert all(sha(path) == value for path, value in p["input_sha256"].items()), "Frozen source changed"
    return p


def label_one(seed, row):
    folder = OUT / f"pool_{seed}" / "labels" / row["id"]
    identity = {"netlist_sha256": sha(row["netlist"]), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    path = folder / "label.json"
    if path.exists():
        record = read(path)
        assert record["identity"] == identity
        return record
    seed_value = int(hashlib.sha256(f"activity-pool39-v1:20261027:{seed}:{row['id']}".encode()).hexdigest()[:16], 16)
    result = simulate(Path(row["netlist"]), folder, seed=seed_value)
    assert result["inputs"] == row["graph"]["globals"][2]
    assert result["outputs"] == row["graph"]["globals"][3]
    result.update(id=row["id"], pool_seed=seed, identity=identity)
    write(path, result)
    return result


def label(workers):
    check()
    jobs = [(seed, r) for seed in POOL_SEEDS for r in load_jsonl(pool_dir(seed) / "dataset.jsonl")]
    labels = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(label_one, seed, r) for seed, r in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            labels[result["pool_seed"], result["id"]] = result
            if i % 128 == 0:
                status("labeling", completed=i, planned=len(jobs))
                print({"labels_complete": i}, flush=True)
    for seed in POOL_SEEDS:
        rows = load_jsonl(pool_dir(seed) / "dataset.jsonl")
        path = OUT / f"pool_{seed}" / "dataset.jsonl"
        with path.open("w") as f:
            for row in rows:
                kept = {k: row[k] for k in ("id", "source", "split", "family", "netlist", "recipe", "graph")}
                f.write(json.dumps({**kept, **labels[seed, row["id"]]}) + "\n")
    write(OUT / "label_audit.json", {"planned": 1280, "successes": len(labels), "failures": 0,
          "datasets_sha256": {str(OUT / f"pool_{s}" / "dataset.jsonl"): sha(OUT / f"pool_{s}" / "dataset.jsonl") for s in POOL_SEEDS}})
    status("labels_complete", completed=len(labels))


def fit_job(pool_seed, seed):
    import torch
    from activity_labels import data
    from train_downstream import fit_gnn, tensors_from_rows
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _, _, cells, pins, base, val, _, _ = data()
    path = OUT / f"pool_{pool_seed}" / f"seed{seed}.pt"
    meta_path = path.with_suffix(".metadata.json")
    dataset = path.parent / "dataset.jsonl"
    identity = {"dataset_sha256": sha(dataset), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    if meta_path.exists():
        meta = read(meta_path)
        assert meta["identity"] == identity and meta["checkpoint_sha256"] == sha(path)
        return meta
    adapted = [{**r, "max_arrival_ns": r["toggle_fraction"]} for r in load_jsonl(dataset)]
    aug, acells, apins = tensors_from_rows(adapted, load_specs())
    assert cells == acells and pins == apins and len(aug) == 256
    cfg = read(OUT / "frozen_protocol.json")["predictor"]
    _, _, _, _, meta = fit_gnn(base, aug, val, cfg, len(cells), len(pins), seed, path)
    meta["validation_MAE_fraction"] = meta.pop("validation_MAE_ns")
    trace = read(path.with_suffix(".trace.json"))
    for r in trace:
        r["validation_MAE_fraction"] = r.pop("validation_MAE_ns")
    write(path.with_suffix(".trace.json"), trace)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    obj.update(label_unit="fraction", target="mean_PO_transition_fraction", augmentation_per_batch=8)
    torch.save(obj, path)
    meta.update(pool_seed=pool_seed, seed=seed, checkpoint_path=str(path), checkpoint_sha256=sha(path), identity=identity)
    assert meta["parameter_count"] == 81521
    write(meta_path, meta)
    return meta


def train(workers):
    check()
    audit = read(OUT / "label_audit.json")
    assert audit["successes"] == 1280 and all(sha(p) == h for p, h in audit["datasets_sha256"].items())
    fits = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(fit_job, p, s) for p in POOL_SEEDS for s in SEEDS]
        for i, f in enumerate(as_completed(jobs), 1):
            meta = f.result()
            fits.append(meta)
            status("training", completed=i, planned=15)
            print({"fit_complete": i, **meta}, flush=True)
    assert len(fits) == 15
    write(OUT / "all_fits_complete.json", {"created_utc": now(), "fits": fits, "test_scored": False})
    status("fits_complete", completed=15)


def cohorts():
    from activity_labels import data
    from train_downstream import tensors_from_rows
    _, _, cells, pins, _, _, test, _ = data()
    rows = [{**r, "max_arrival_ns": r["activity"]["toggle_fraction"]} for r in load_jsonl(CONF / "dataset.jsonl")]
    new, cc, pp = tensors_from_rows(rows, load_specs())
    assert cells == cc and pins == pp
    return cells, pins, {"original": test, "previous_confirmation": new}


def control_errors(cohort, items):
    import numpy as np
    path = ACT / "test_predictions.csv" if cohort == "original" else CONF / "test_predictions.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    errors = {}
    for group in CONTROLS:
        if cohort == "original":
            count = 0 if group == "real_only" else 8
            selected = [r for r in rows if r["model"] == "PinGNN" and r["group"] == group and int(r["augmentation_per_batch"]) == count]
            ykey, pkey = "y_fraction", "prediction_fraction"
        else:
            selected = [r for r in rows if r["task"] == "activity" and r["group"] == group]
            # Previously-confirmed real-stitch used75%; rescore the frozen50% model below.
            if group == "real_stitch":
                from train_downstream import Predictor, predict
                import torch
                values = []
                for seed in SEEDS:
                    obj = torch.load(ACT / "training" / f"{group}_aug8_seed{seed}.pt", weights_only=False, map_location="cpu")
                    specs = load_specs()
                    nc = len(specs)
                    npin = len({p for s in specs.values() for p in s["inputs"] + s["outputs"]})
                    cfg = obj["config"]
                    model = Predictor(nc, npin, cfg["hidden"], cfg["layers"])
                    model.load_state_dict(obj["model"])
                    values.append(np.abs(predict(model, items, obj["scalers"], obj["ymean"], obj["ystd"]) - np.asarray([r["y"] for r in items])))
                errors[group] = np.asarray(values)
                continue
            ykey, pkey = "target", "prediction"
        index = {(int(r["seed"]), r["id"]): r for r in selected}
        assert len(index) == 3 * len(items)
        a = []
        for s in SEEDS:
            for item in items:
                assert abs(float(index[s, item["id"]][ykey]) - item["y"]) < 1e-14
            a.append([abs(float(index[s, item["id"]][pkey]) - item["y"]) for item in items])
        errors[group] = np.asarray(a)
    return errors


def evaluate():
    import numpy as np
    import torch
    from train_downstream import Predictor, predict
    torch.set_num_threads(2)
    check()
    complete = read(OUT / "all_fits_complete.json")
    assert len(complete["fits"]) == 15
    cells, pins, tests = cohorts()
    predictions, details, per_pool, summaries, comparisons = [], [], [], [], []
    for cohort, test in tests.items():
        errors = {}
        y = np.asarray([r["y"] for r in test])
        for fit in complete["fits"]:
            assert sha(fit["checkpoint_path"]) == fit["checkpoint_sha256"]
            obj = torch.load(fit["checkpoint_path"], weights_only=False, map_location="cpu")
            cfg = obj["config"]
            model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
            model.load_state_dict(obj["model"])
            values = predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])
            p, s = fit["pool_seed"], fit["seed"]
            errors[p, s] = np.abs(values - y)
            details.append({"cohort": cohort, "pool_seed": p, "seed": s, "MAE_fraction": float(errors[p, s].mean())})
            for item, value in zip(test, values):
                predictions.append({"cohort": cohort, "pool_seed": p, "seed": s, "id": item["id"], "family": item["family"],
                                    "target_fraction": item["y"], "prediction_fraction": float(value)})
        a = np.asarray([[errors[p, s] for s in SEEDS] for p in POOL_SEEDS])
        pm = a.mean((1, 2))
        for i, p in enumerate(POOL_SEEDS):
            per_pool.append({"cohort": cohort, "pool_seed": p, "available_components": 39,
                "used_components": read(pool_dir(p) / "label_audit.json")["unique_used_component_files"],
                "MAE_fraction_mean": float(pm[i]), "MAE_seed_SD_fraction": float(a[i].mean(1).std(ddof=1))})
        summaries.append({"cohort": cohort, "pools": 5, "seeds": 3, "MAE_fraction": float(a.mean()),
                          "pool_mean_SD_fraction": float(pm.std(ddof=1)), "MAE_percentage_points": float(a.mean() * 100)})
        fam = np.asarray([r["family"] for r in test])
        names = sorted(set(fam))
        indices = [np.flatnonzero(fam == f) for f in names]
        counts = np.asarray([len(ix) for ix in indices])
        rng = np.random.default_rng(20261032)
        fd = rng.integers(0, len(names), size=(5000, len(names)))
        pd = rng.integers(0, 5, size=(5000, 5))
        for group, ce in control_errors(cohort, test).items():
            delta = a.mean(1) - ce.mean(0)[None, :]
            sums = np.asarray([[d[ix].sum() for ix in indices] for d in delta])
            boot = np.asarray([sums[ps][:, fs].sum() / (len(ps) * counts[fs].sum()) for ps, fs in zip(pd, fd)])
            lo, hi = np.quantile(boot, [.025, .975])
            comparisons.append({"cohort": cohort, "control": group, "ELDA_MAE_fraction": float(a.mean()),
                "control_MAE_fraction": float(ce.mean()), "MAE_reduction_percent": float(-100 * delta.mean() / ce.mean()),
                "delta_fraction": float(delta.mean()), "pool_family_CI95_low": float(lo), "pool_family_CI95_high": float(hi),
                "pools_improved": int((pm < ce.mean()).sum()),
                "seeds_improved_after_pool_average": int((a.mean((0, 2)) < ce.mean(1)).sum()),
                "families": len(names), "samples": len(test)})
    for name, rows in (("test_predictions", predictions), ("per_seed", details), ("per_pool", per_pool),
                       ("summary", summaries), ("paired_comparisons", comparisons)):
        write_csv(OUT / f"{name}.csv", rows)
    write(OUT / "results.json", {"summary": summaries, "per_pool": per_pool, "comparisons": comparisons,
          "all_fits_complete_sha256": sha(OUT / "all_fits_complete.json"), "protocol_sha256": sha(OUT / "frozen_protocol.json")})
    status("complete", fits=15, labels=1280, prediction_sets=30)
    print(json.dumps({"summary": summaries, "comparisons": comparisons}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "label", "train", "evaluate"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action in ("label", "train"):
        {"label": label, "train": train}[args.action](args.workers)
    else:
        {"freeze": freeze, "evaluate": evaluate}[args.action]()
