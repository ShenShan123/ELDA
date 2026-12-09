"""Unstitched augmentation: frozen generated circuits used directly, without multi-component stitching.

Stitching four components inflates size-dependent targets (wirelength, power) well beyond
the real distribution, for real components too. Here every eligible frozen combinational
ELDA / Frequency-Sampler circuit is labeled and used as-is. Real splits, labels, predictor,
mixing grid and selection rule are those of the placement study. No generator calls.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import placement_downstream as pd
from audit_frozen import HERE, read, sha, write
from build_downstream import LIBERTY, label_sta, library_cells, load_jsonl, load_specs, stitch_graph
from stitch_sta_pilot import read_module

OUT = HERE / "run_20261030_unstitched"
POOLS = {"elda_single": "ELDA", "frequency_single": "FrequencySampler"}
GROUPS = ("real_only", "frequency_single", "elda_single", "extra_real")
TASKS = {
    "max_arrival_ps": "Pre-layout max PI->PO arrival, OpenSTA (ps)",
    "toggle_pp": "Mean primary-output toggle rate over 4,096 random vectors, Icarus (percentage points)",
    **pd.TASKS,
}
PLACEMENT_TASKS = tuple(pd.TASKS)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def freeze():
    OUT.mkdir(exist_ok=True)
    placement = read(pd.HERE / "run_20261030_placement/frozen_protocol.json")
    protocol = {
        "name": "ELDA unstitched-augmentation downstream study",
        "client_date": "2026-10-30", "exploratory": True,
        "motivation": "Stitched augmentation inflated size-dependent labels for all sources (incl. real stitches); observed on placement tasks before this freeze.",
        "prior_observation": "Stitched-protocol outcomes for timing, activity, power and placement tasks were observed. No unstitched outcomes observed at freeze.",
        "pools": {g: f"pilot_fullpool_v3/{n}/pool_manifest.jsonl: all frozen attempts that pass frozen Yosys and are combinational" for g, n in POOLS.items()},
        "augmentation": "Every eligible circuit, once, unchanged (single-module wrapper identical to real circuits); structural-fingerprint collisions with val/test rejected.",
        "tasks": TASKS, "labels": {"timing": "build_downstream.label_sta", "activity": "activity_labels.simulate, per-id seed",
                                   "placement": placement["flow"]},
        "predictor": placement["predictor"], "parameter_count_expected": placement["parameter_count_expected"],
        "augmentation_per_batch_grid": list(pd.COUNTS), "groups": list(GROUPS), "seeds": list(pd.SEEDS),
        "selection": placement["selection"],
        "limitations": ["Pool sizes differ (all eligible circuits are used).",
                        "Same held-out test families as the earlier studies."],
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == protocol, "Frozen protocol mismatch"
    else:
        write(target, {**protocol, "created_utc": now()})


def build():
    freeze()
    specs = load_specs()
    known, sequential = library_cells(LIBERTY)
    real = [r for r in load_jsonl(pd.HERE / "run_20261030_placement/dataset.jsonl") if r["source"] == "real"]
    heldout = {r["graph"]["structure_fingerprint"] for r in real if r["split"] in ("val", "test")}
    rng, rows, rejected = random.Random(20261030), [], []
    for group, name in POOLS.items():
        for entry in load_jsonl(pd.HERE / f"pilot_fullpool_v3/{name}/pool_manifest.jsonl"):
            if entry.get("frozen_yosys_valid") is False:
                continue
            try:
                module = read_module(entry["path"], known, sequential)
            except ValueError:
                continue
            module["provenance"] = entry
            sid = f"{group}_{entry['attempt']:04d}" if isinstance(entry.get("attempt"), int) else f"{group}_{len(rows):04d}"
            folder = OUT / "netlists" / sid
            folder.mkdir(parents=True, exist_ok=True)
            graph, recipe = stitch_graph([module], folder / "design.v", specs, rng, 4)
            write(folder / "recipe.json", recipe)
            if graph["structure_fingerprint"] in heldout:
                rejected.append(sid)
                continue
            rows.append({"id": sid, "source": group, "split": "augmentation", "family": None, "family_sources": [],
                         "netlist": str((folder / "design.v").resolve()), "recipe": str(folder / "recipe.json"), "graph": graph})
    write(OUT / "construction.json", {"counts": {g: sum(r["source"] == g for r in rows) for g in POOLS}, "rejected": rejected})
    return real, rows


def label(row):
    import activity_labels
    folder = Path(row["netlist"]).parent
    sta = label_sta(Path(row["netlist"]), LIBERTY, folder / "sta")
    assert sta["status"] == "ok", f"STA {sta['status']}: {sta.get('errors')}"
    seed = int(hashlib.sha256(("activity-v1:20261028:" + row["id"]).encode()).hexdigest()[:16], 16)
    act = activity_labels.simulate(Path(row["netlist"]), folder / "activity", seed=seed)
    place = pd.label_one(row, folder / "placement")
    return {"max_arrival_ps": 1000 * sta["max_arrival_ns"], "toggle_pp": 100 * act["toggle_fraction"],
            **{k: place[k] for k in PLACEMENT_TASKS}}


def label_all(workers):
    real, rows = build()
    labels, failures = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(label, row): row["id"] for row in rows}
        for future in as_completed(futures):
            try:
                labels[futures[future]] = future.result()
            except Exception as exc:
                failures[futures[future]] = repr(exc)[:300]
    write(OUT / "label_failures.json", failures)
    timing = {r["id"]: r for r in load_jsonl(pd.HERE / "run_20261025/dataset/dataset.jsonl")}
    activity = {r["id"]: r for r in load_jsonl(pd.HERE / "run_20261027_activity/dataset.jsonl")}
    with (OUT / "dataset.jsonl").open("w") as handle:
        for r in real:
            handle.write(json.dumps({**r, "max_arrival_ps": 1000 * timing[r["id"]]["max_arrival_ns"],
                                     "toggle_pp": 100 * activity[r["id"]]["toggle_fraction"]}) + "\n")
        for r in rows:
            if r["id"] in labels:
                handle.write(json.dumps({**r, **labels[r["id"]]}) + "\n")
    counts = {g: sum(1 for r in rows if r["source"] == g and r["id"] in labels) for g in POOLS}
    write(OUT / "label_audit.json", {"real": len(real), "augmentation_labeled": counts, "failed": len(failures),
                                     "dataset_sha256": sha(OUT / "dataset.jsonl")})
    print(json.dumps({"labeled": counts, "failed": len(failures)}), flush=True)


def data(task):
    from train_downstream import select_unique_extra, tensors_from_rows
    rows = load_jsonl(OUT / "dataset.jsonl")
    items, cells, pins = tensors_from_rows([{**r, "max_arrival_ns": r[task]} for r in rows], load_specs())
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    assert len(real) == 765 and len(val) == 192 and len(test) == 256
    groups = {g: ([] if g == "real_only" else select_unique_extra(real) if g == "extra_real"
                  else [r for r in items if r["source"] == g]) for g in GROUPS}
    assert all(groups[g] for g in GROUPS if g != "real_only")
    return cells, pins, real[:64], val, test, groups


def use_this_study():
    # The placement study's fit/select/evaluate code reads these module globals.
    pd.OUT, pd.TASKS, pd.GROUPS, pd.data, pd.freeze = OUT, TASKS, GROUPS, data, freeze


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("label", "fit", "evaluate", "run"))
    p.add_argument("--workers", type=int, default=48)
    args = p.parse_args()
    use_this_study()
    if args.command in ("label", "run"):
        label_all(args.workers)
    if args.command in ("fit", "run"):
        pd.fit_all(args.workers)
    if args.command in ("evaluate", "run"):
        pd.evaluate()


if __name__ == "__main__":
    main()
