"""Graph-generator augmentation control, v3 (2026-11-18). Fixes v2, which looked for each netlist only inside the
reassessment folder and so missed the 69 AutoGraph and 144 G2PT netlists the reassessment reused from the archive;
v3 reads every netlist from its recorded verilog_path (candidates.jsonl). v2 outputs are kept as a record.

v2 description: Identical to graphgen_augmentation_control.py except the pools
use the repaired netlists of run_20261028_completion_reassessment: the unchanged repair algorithm applied to the exact
Table I cohorts (DiGress epoch 20), the same netlists as Table I. v1 used an earlier repair run (DiGress epoch 12).

Original description (v1): versioned extension of unstitched_downstream.py.

Question: do repaired graph-generator netlists help the downstream predictors as ELDA circuits do?
Everything is the frozen unstitched study except the augmentation pools:
  * pools: the netlists produced by the paper's repair procedure for AutoGraph, G2PT and DiGress
    (eda_synthesis_baselines/reports/final_baseline/deterministic_repair_burden_20260630/models/<m>/attempts/*),
    keeping every netlist that is combinational and free of combinational loops (the eligibility of the ELDA pool:
    frozen-Yosys-valid and combinational; loops are excluded because timing labels are undefined on them);
  * same single-module wrapper, structural-fingerprint rejection against val/test, labels (STA, Icarus activity,
    OpenROAD placement), real splits, predictor, 25/50/75% grid, three seeds and validation selection;
  * tasks: the four Table III tasks of the unstitched study.
real_only is refit as a reproducibility check against run_20261030_unstitched (same seeds and data).
No frozen file is modified; outputs go to run_20261116_graphgen_control/.
Usage: python graphgen_augmentation_control.py run --workers 24
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import placement_downstream as pd
import unstitched_downstream as ud
from audit_frozen import HERE, read, sha, write
from build_downstream import LIBERTY, library_cells, load_jsonl, load_specs, stitch_graph
from stitch_sta_pilot import read_module

OUT = HERE / "run_20261118_graphgen_control_v3"
FROZEN = HERE / "run_20261030_unstitched"
REPAIRED = HERE / "run_20261028_completion_reassessment/attempts"
POOLS = {"autograph_repaired": "AutoGraph", "g2pt_repaired": "G2PT", "digress_repaired": "DiGress"}
POOLED = "graphgen_all"   # union of the three pools, closer in size to the ELDA pool (189)
GROUPS = ("real_only",) + tuple(POOLS) + (POOLED,)
TASKS = {k: ud.TASKS[k] for k in ("placed_arrival_ps", "internal_hpwl_um", "placed_dynamic_power_uW", "toggle_pp")}

_spec = importlib.util.spec_from_file_location(
    "fidelity_compute", HERE.parents[0] / "fidelity_celltype_depth_20261116/compute.py")
fid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fid)


def loop_free(path):
    cells, edges = fid.from_verilog(Path(path).read_text())
    return fid.depth_of(cells, edges) is not None


def freeze():
    OUT.mkdir(exist_ok=True)
    base = read(FROZEN / "frozen_protocol.json")
    protocol = {
        "name": "Graph-generator augmentation control (extension of the unstitched study)",
        "client_date": "2026-11-18", "exploratory": True,
        "motivation": "Reviewer question: do repaired graph-generator netlists help as much as ELDA circuits?",
        "prior_observation": "v1 (earlier repair run) outcomes observed; v2 changes only the netlist source to match Table I.",
        "pools": {**{g: f"repaired netlists of {m}: combinational and loop-free" for g, m in POOLS.items()},
                  POOLED: "union of the three graph-generator pools"},
        "augmentation": base["augmentation"], "tasks": TASKS, "labels": base["labels"],
        "predictor": base["predictor"], "parameter_count_expected": base["parameter_count_expected"],
        "augmentation_per_batch_grid": list(pd.COUNTS), "groups": list(GROUPS), "seeds": list(pd.SEEDS),
        "selection": base["selection"],
        "comparison": "ELDA, Frequency and extra-real rows are the frozen run_20261030_unstitched results; real_only is "
                      "refit here and must reproduce them.",
        "limitations": ["Pool sizes differ (all eligible circuits are used).",
                        "Graph-generator pools exclude netlists with combinational loops."],
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == protocol, "Frozen protocol mismatch"
    else:
        write(target, {**protocol, "created_utc": ud.now()})


def build():
    freeze()
    specs = load_specs()
    known, sequential = library_cells(LIBERTY)
    real = [r for r in load_jsonl(FROZEN / "dataset.jsonl") if r["source"] == "real"]
    heldout = {r["graph"]["structure_fingerprint"] for r in real if r["split"] in ("val", "test")}
    rng, rows, rejected = random.Random(20261030), [], {g: {} for g in POOLS}
    records = [json.loads(line) for line in open(REPAIRED.parent / "candidates.jsonl")]
    for group, model in POOLS.items():
        for rec in sorted((r for r in records if r["method"] == model), key=lambda r: r["attempt"]):
            path = Path(rec["verilog_path"]) if rec.get("verilog_path") else None
            reason = None
            if path is None or not path.exists():
                reason = "no_netlist"
            else:
                try:
                    module = read_module(str(path), known, sequential)
                except ValueError as exc:
                    reason = str(exc)
                else:
                    if not loop_free(path):
                        reason = "combinational_loop"
            if reason:
                rejected[group][reason] = rejected[group].get(reason, 0) + 1
                continue
            sid = f"{group}_{rec['attempt']:04d}"
            folder = OUT / "netlists" / sid
            folder.mkdir(parents=True, exist_ok=True)
            module["provenance"] = {"path": str(path)}
            graph, recipe = stitch_graph([module], folder / "design.v", specs, rng, 4)
            write(folder / "recipe.json", recipe)
            if graph["structure_fingerprint"] in heldout:
                rejected[group]["heldout_fingerprint"] = rejected[group].get("heldout_fingerprint", 0) + 1
                continue
            rows.append({"id": sid, "source": group, "split": "augmentation", "family": None, "family_sources": [],
                         "netlist": str((folder / "design.v").resolve()), "recipe": str(folder / "recipe.json"), "graph": graph})
    write(OUT / "construction.json", {"counts": {g: sum(r["source"] == g for r in rows) for g in POOLS}, "rejected": rejected})
    return real, rows


def label_all(workers):
    real, rows = build()
    labels, failures = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(ud.label, row): row["id"] for row in rows}
        for future in as_completed(futures):
            try:
                labels[futures[future]] = future.result()
            except Exception as exc:  # recorded per circuit, never dropped silently
                failures[futures[future]] = repr(exc)[:300]
    write(OUT / "label_failures.json", failures)
    with (OUT / "dataset.jsonl").open("w") as handle:
        for r in real:
            handle.write(json.dumps(r) + "\n")
        for r in rows:
            if r["id"] in labels:
                handle.write(json.dumps({**r, **labels[r["id"]]}) + "\n")
    counts = {g: sum(1 for r in rows if r["source"] == g and r["id"] in labels) for g in POOLS}
    write(OUT / "label_audit.json", {"real": len(real), "augmentation_labeled": counts, "failed": len(failures),
                                     "dataset_sha256": sha(OUT / "dataset.jsonl")})
    print(json.dumps({"labeled": counts, "failed": len(failures)}), flush=True)


def data(task):
    from train_downstream import tensors_from_rows
    rows = load_jsonl(OUT / "dataset.jsonl")
    items, cells, pins = tensors_from_rows([{**r, "max_arrival_ns": r[task]} for r in rows], load_specs())
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    assert len(real) == 765 and len(val) == 192 and len(test) == 256
    groups = {g: ([] if g == "real_only" else [r for r in items if r["source"] in POOLS] if g == POOLED
                  else [r for r in items if r["source"] == g]) for g in GROUPS}
    assert all(groups[g] for g in GROUPS if g != "real_only")
    return cells, pins, real[:64], val, test, groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("label", "fit", "evaluate", "run"))
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    pd.OUT, pd.TASKS, pd.GROUPS, pd.data, pd.freeze = OUT, TASKS, GROUPS, data, freeze
    if args.command in ("label", "run"):
        label_all(args.workers)
    if args.command in ("fit", "run"):
        pd.fit_all(args.workers)
    if args.command in ("evaluate", "run"):
        pd.evaluate()


if __name__ == "__main__":
    main()
