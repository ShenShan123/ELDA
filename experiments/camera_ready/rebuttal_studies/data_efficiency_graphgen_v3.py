"""Data-efficiency curve for pooled graph-generator augmentation, v2 (2026-11-18): pools from graphgen_augmentation_control_v3
(the Table I netlists). Otherwise identical to v1. Original description: versioned extension of data_efficiency.py.

Adds one group, graphgen_all (the 121 combinational, loop-free repaired AutoGraph/G2PT/DiGress netlists of
run_20261116_graphgen_control), at every budget of the frozen data-efficiency study, for all five Fig. 4 tasks.
Pin-level labels for these netlists come from pin_timing_downstream.label_one with its frozen flow.
Predictor, budgets, 25/50/75% grid, seeds, validation selection and test set are those of data_efficiency.py.
real_only is refit at every budget and must reproduce run_20261102_data_efficiency.
No frozen file is modified; outputs go to run_20261116_data_efficiency_graphgen/.
Usage: python data_efficiency_graphgen.py run --workers 32
"""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

import data_efficiency as de
import pin_timing_downstream as ptd
from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl

OUT = HERE / "run_20261118_data_efficiency_graphgen_v3"
CONTROL = HERE / "run_20261118_graphgen_control_v3"
POOLED = "graphgen_all"
GROUPS = ("real_only", POOLED)


def freeze():
    OUT.mkdir(exist_ok=True)
    base = read(HERE / "run_20261102_data_efficiency/frozen_protocol.json")
    protocol = {k: v for k, v in base.items() if k not in ("created_utc", "source_sha256", "real_only_extra_budgets")}
    protocol.update({
        "name": "Data-efficiency curve for pooled graph-generator augmentation",
        "client_date": "2026-11-18",
        "prior_observation": "Budget-64 graph-level outcomes of the graph-generator control observed; no other budget "
                             "and no pin-level graph-generator outcome observed at freeze.",
        "groups": list(GROUPS),
        "pool": "graphgen_all: the 121 combinational, loop-free repaired graph-generator netlists of run_20261116_graphgen_control",
        "reproducibility": "real_only refit at every budget must equal run_20261102_data_efficiency",
        "source_sha256": {str(CONTROL / "dataset.jsonl"): sha(CONTROL / "dataset.jsonl"),
                          str(de.PIN_SOURCE / "dataset.jsonl"): sha(de.PIN_SOURCE / "dataset.jsonl")},
    })
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == protocol, "Frozen protocol mismatch"
    else:
        write(target, {**protocol, "created_utc": de.now()})


def label_pins(workers):
    """Pin-level labels for the pooled netlists, frozen pin-timing flow; written under OUT/pin."""
    pin_out = OUT / "pin"
    pin_out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(de.PIN_SOURCE / "frozen_protocol.json", pin_out / "frozen_protocol.json")
    ptd.OUT = pin_out
    rows = [r for r in load_jsonl(CONTROL / "dataset.jsonl") if r["source"] != "real"]
    labels, failures = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(ptd.label_one, row): row["id"] for row in rows}
        for future in as_completed(futures):
            try:
                labels[futures[future]] = future.result()
            except Exception as exc:  # recorded, never dropped silently
                failures[futures[future]] = repr(exc)[:300]
    write(OUT / "pin_label_failures.json", failures)
    real = [r for r in load_jsonl(de.PIN_SOURCE / "dataset.jsonl") if r["source"] == "real"]
    with (OUT / "pin_dataset.jsonl").open("w") as handle:
        for r in real:
            handle.write(json.dumps(r) + "\n")
        for r in rows:
            if r["id"] in labels:
                handle.write(json.dumps({**r, "node_arrival_ps": labels[r["id"]]["node_arrival_ps"]}) + "\n")
    write(OUT / "pin_label_audit.json", {"labeled": len(labels), "failed": len(failures),
                                         "dataset_sha256": sha(OUT / "pin_dataset.jsonl")})


def data(task, budget):
    import torch
    from build_downstream import load_specs
    from train_downstream import tensors_from_rows
    pin = task == "node_arrival_ps"
    rows = load_jsonl(OUT / "pin_dataset.jsonl" if pin else CONTROL / "dataset.jsonl")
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
    groups = {"real_only": [], POOLED: [r for r in items if r["source"] not in ("real",)]}
    assert groups[POOLED]
    return cells, pins, real[:budget], val, test, groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("label", "fit", "evaluate", "run"))
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    de.OUT, de.GROUPS, de.REAL_ONLY_EXTRA_BUDGETS, de.data, de.freeze = OUT, GROUPS, (), data, freeze
    freeze()
    if args.command in ("label", "run"):
        label_pins(args.workers)
    if args.command in ("fit", "run"):
        de.fit_all(args.workers)
    if args.command in ("evaluate", "run"):
        de.evaluate()


if __name__ == "__main__":
    main()
