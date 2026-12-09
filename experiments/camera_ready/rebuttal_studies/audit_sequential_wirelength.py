"""Exploratory audit and fixed controls for the sequential wirelength result.

Does not replace the original comparison or choose settings from test results.
All controls use the original 50% mixture and three seeds, with one fixed random
priority order to make equal-sized pools comparable. No GPU or generator calls.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write, write_csv
from build_downstream import load_jsonl, load_specs
import sequential_downstream as seq

OUT = HERE / "run_20261102_sequential/wirelength_audit"
TASK = "internal_hpwl_um"
CONTROLS = ("elda_matched165", "elda_nonzero_full", "elda_nonzero_matched165")


def control_ids():
    rows = load_jsonl(seq.OUT / "dataset.jsonl")
    pool = sorted((r for r in rows if r["source"] == "elda_single"), key=lambda r: r["id"])
    random.Random(20261102).shuffle(pool)
    connected = [r for r in pool if r["graph"]["edges"]]
    return {"elda_matched165": [r["id"] for r in pool[:165]],
            "elda_nonzero_full": [r["id"] for r in connected],
            "elda_nonzero_matched165": [r["id"] for r in connected[:165]]}


def freeze():
    protocol = {
        "name": "Exploratory sequential wirelength audit", "revision": 1,
        "prior_observations": "Original validation/test outcomes and pool zero-edge imbalance already observed. These are diagnostic controls, not a new confirmation or a basis for test-based configuration selection.",
        "hypotheses": ["Excess zero-cell-edge augmentation reduces useful internal-wirelength supervision.",
                       "Pool size or diversity contributes separately from zero-edge content."],
        "predictor": read(seq.OUT / "frozen_protocol.json")["predictor"],
        "task": TASK, "seeds": list(seq.SEEDS), "augmentation_per_batch": 8,
        "selection": "Fixed 50% mixture in every control. Checkpoints selected only by original validation MAE. Report every control; no selection among controls.",
        "pool_sampling": "One random priority ordering (seed 20261102); truncate before/after filtering graph.edges empty. No test-derived bin matching or labels used for pool sampling.",
        "control_ids": control_ids(), "dataset_sha256": sha(seq.OUT / "dataset.jsonl"),
        "original_validation_selection_sha256": sha(seq.OUT / "revision1/validation_selection.json"),
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert read(target) == protocol, "Audit input changed"
    else:
        write(target, protocol)


def data(task, budget):
    cells, pins, base, val, test, groups = seq.data(task)
    by_id = {r["id"]: r for r in groups["elda_single"]}
    for group, ids in read(OUT / "frozen_protocol.json")["control_ids"].items():
        groups[group] = [by_id[rid] for rid in ids]
    return cells, pins, base, val, test, groups


def fit_job(group, seed):
    import data_efficiency as de
    de.OUT, de.data = OUT, data
    return de.fit_job(TASK, 64, group, 8, seed)


def fit(workers):
    freeze()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fit_job, g, s) for g in CONTROLS for s in seq.SEEDS]):
            print(json.dumps(future.result()), flush=True)


def summarize(errors, families):
    import numpy as np
    fam = np.asarray(families)
    return {"MAE": float(errors.mean()), "family_macro_MAE": float(np.mean([errors[fam == f].mean() for f in sorted(set(families))]))}


def evaluate():
    import numpy as np
    import torch
    from train_downstream import Predictor, predict
    torch.set_num_threads(2)
    freeze()
    config = read(OUT / "frozen_protocol.json")["predictor"]
    cells, pins, base, val, test, groups = data(TASK, 64)
    all_rows = {r["id"]: r for r in load_jsonl(seq.OUT / "dataset.jsonl")}
    for name in ("real_only", "frequency_single", "elda_single", "extra_real"):
        groups.setdefault(name, [])
    summary, predictions, errors = [], [], {}
    for group in (*seq.GROUPS, *CONTROLS):
        count = 0 if group == "real_only" else 8
        folder = OUT if group in CONTROLS else seq.OUT
        split_errors = defaultdict(list)
        for seed in seq.SEEDS:
            ckpt = folder / "training" / TASK / f"R64_{group}_aug{count}_seed{seed}.pt"
            obj = torch.load(ckpt, map_location="cpu", weights_only=False)
            model = Predictor(len(cells), len(pins), config["hidden"], config["layers"])
            model.load_state_dict(obj["model"])
            for split, items in (("val", val), ("test", test)):
                y = np.asarray([r["y"] for r in items])
                p = predict(model, items, obj["scalers"], obj["ymean"], obj["ystd"])
                split_errors[split].append(np.abs(p - y))
                for item, prediction in zip(items, p):
                    predictions.append({"group": group, "seed": seed, "split": split, "id": item["id"],
                                        "family": item["family"], "y": item["y"], "prediction": float(prediction)})
        for split, items in (("val", val), ("test", test)):
            error = np.mean(split_errors[split], axis=0)
            errors[group, split] = error
            summary.append({"group": group, "split": split, "pool_size": len(groups[group]),
                            "augmentation_per_batch": count, **summarize(error, [r["family"] for r in items])})
    write_csv(OUT / "control_summary.csv", summary)
    write_csv(OUT / "control_predictions.csv", predictions)
    comparisons = []
    family = np.asarray([r["family"] for r in test])
    for group in (*seq.GROUPS[1:], *CONTROLS):
        for ref in ("real_only", "frequency_single", "elda_single"):
            if ref == group:
                continue
            delta = errors[group, "test"] - errors[ref, "test"]
            rng = np.random.default_rng(20261102)
            sums = np.asarray([delta[family == f].sum() for f in sorted(set(family))])
            sizes = np.asarray([sum(family == f) for f in sorted(set(family))])
            indices = rng.integers(len(sizes), size=(10000, len(sizes)))
            bootstrap = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
            comparisons.append({"group": group, "reference": ref, "MAE_delta": float(delta.mean()),
                                "conditional_family_bootstrap_95CI": np.quantile(bootstrap, [.025, .975]).tolist()})
    strata = []
    for name, mask in {
        "all": np.ones(len(test), dtype=bool),
        "positive_hpwl": np.asarray([r["y"] > 0 for r in test]),
        "exclude_exact_val_test_duplicate": np.asarray([r["id"] != "real_test_0066" for r in test]),
        "large_cells_ge100": np.asarray([len(all_rows[r["id"]]["graph"]["cell_types"]) >= 100 for r in test]),
        "hpwl_ge200": np.asarray([r["y"] >= 200 for r in test]),
        "hpwl_lt200": np.asarray([r["y"] < 200 for r in test]),
    }.items():
        for group in (*seq.GROUPS, *CONTROLS):
            strata.append({"stratum": name, "group": group, "n": int(mask.sum()), "MAE": float(errors[group, "test"][mask].mean())})
    write_csv(OUT / "control_strata.csv", strata)
    write(OUT / "control_comparisons.json", {"scope": "Exploratory; fixed observed 3 training seeds, resampling 33 test families; not a new confirmation.", "comparisons": comparisons})
    write(OUT / "STATUS.json", {"stage": "complete", "dataset_sha256": sha(seq.OUT / "dataset.jsonl")})
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "fit", "evaluate", "run"))
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    freeze()
    if args.command in ("fit", "run"):
        fit(args.workers)
    if args.command in ("evaluate", "run"):
        evaluate()


if __name__ == "__main__":
    main()
