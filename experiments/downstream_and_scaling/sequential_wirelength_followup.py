"""Wirelength-only follow-up: remove the timing-specific clock-source filter.

Frozen exploratory comparison on all valid sequential candidates, with original
clock-filtered controls and equal-256-pool controls. The prior test results were
observed; this is not an independent confirmation. No GPU or generator calls.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import sequential_downstream as old
import placement_downstream as pd
from audit_frozen import HERE, read, sha, write, write_csv
from build_downstream import load_jsonl, load_specs

OUT = HERE / "run_20261103_sequential_wirelength_followup"
TASKS = {"internal_hpwl_um": "Placed internal-net HPWL, um"}
GROUPS = ("real_only", "frequency_pi", "elda_pi", "frequency_all", "elda_all",
          "frequency_256", "elda_256", "extra_real")


def status(stage, **extra):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": old.now(), **extra})


def freeze():
    target = OUT / "frozen_protocol.json"
    protocol = {
        "study": "Wirelength-only all-sequential pool follow-up", "exploratory": True,
        "prior_observation": "All original sequential outcomes and zero-edge diagnostics observed. No all-clock pool placement labels or predictor outcomes observed before this freeze.",
        "rationale": "Clock ports driven by PIs is a timing-constraint eligibility rule, unnecessary for placement/HPWL. Include internally driven clocks identically for both generators.",
        "eligibility": "Frozen Yosys-valid, known cells/pins, >=1 sequential cell, >=1 PI/PO, no multiple driver/undriven input/combinational cycle. Sequential feedback allowed. No HPWL or zero-edge filtering.",
        "deduplication": "Keep original base64 and structure-unique extra256. Real test: remove fingerprints occurring anywhere in real train/val and earlier test rows. Generated pools: unique fingerprints, excluding all original real val/test fingerprints; keep earliest attempt. Record every exclusion.",
        "tasks": TASKS, "secondary_labels_only": ["total_hpwl_um"],
        "flow": read(HERE / "run_20261030_placement/frozen_protocol.json")["flow"],
        "predictor": read(old.OUT / "frozen_protocol.json")["predictor"],
        "parameter_count_expected": 81521, "groups": list(GROUPS),
        "real_budget": 64, "seeds": list(old.SEEDS), "augmentation_per_batch_grid": list(old.COUNTS),
        "equal_pool_rule": "256 candidates per generator; random-priority sample without replacement, seed 20261103, fixed before labels. Report both full and equal-size pools.",
        "selection": "Same 25/50/75% mixing grid and 3 seeds for every augmentation group. Lowest mean validation MAE; tie preference 50%,25%,75%. No selection from test outcomes. All 8 groups reported.",
        "limitations": ["Reuses previously observed held-out population; not a fresh confirmation.",
                        "Original real cohort still PI-clock filtered; broadening generated pools alone does not establish general sequential-domain performance.",
                        "HPWL is a placement proxy, not routed wirelength; no CTS or routing."],
        "sources_sha256": {str(p): sha(p) for p in [Path(__file__), old.OUT / "dataset.jsonl",
                                old.OUT / "frozen_protocol.json", HERE / "placement_downstream.py",
                                HERE / "train_downstream.py", *[HERE / f"pilot_fullpool_v3/{n}/pool_manifest.jsonl" for n in old.POOLS.values()]]},
    }
    if target.exists():
        assert read(target) == protocol, "Follow-up protocol/source changed"
    else:
        write(target, protocol)
        status("protocol_frozen")


def build():
    freeze()
    specs = load_specs()
    original = load_jsonl(old.OUT / "dataset.jsonl")
    real = [r for r in original if r["source"] == "real"]
    held = {r["graph"]["structure_fingerprint"] for r in real if r["split"] in ("val", "test")}
    old_ids = {g: [r["id"] for r in original if r["source"] == g] for g in old.POOLS}
    rows, exclusions, counts = [], [], Counter()
    for group, source in old.POOLS.items():
        seen = set()
        for entry in load_jsonl(HERE / f"pilot_fullpool_v3/{source}/pool_manifest.jsonl"):
            rid = f"{group}_{int(entry['attempt']):04d}"
            try:
                if entry.get("frozen_yosys_valid") is False:
                    raise ValueError("frozen_yosys_failure")
                _, body, inputs, outputs, cells = old.parse_module(Path(entry["path"]).read_text(), specs)
                if not any(t in old.CLOCK_PINS for t, _, _ in cells):
                    raise ValueError("no_sequential_cell")
                graph = old.graph_features(inputs, outputs, cells, specs)
                fp = graph["structure_fingerprint"]
                if fp in held:
                    raise ValueError("heldout_fingerprint")
                if fp in seen:
                    raise ValueError("within_pool_duplicate")
                seen.add(fp)
                folder = OUT / "netlists" / rid
                folder.mkdir(parents=True, exist_ok=True)
                old.write_wrapped(body, inputs, outputs, folder / "design.v")
                try:
                    old.eligibility(inputs, cells)
                    pi_clock = True
                except ValueError:
                    pi_clock = False
                rows.append({"id": rid, "source": group, "split": "augmentation", "family": None,
                             "netlist": str((folder / "design.v").resolve()), "graph": graph,
                             "pi_clock_eligible": pi_clock, "original_candidate": entry["path"]})
                counts[group] += 1
            except ValueError as exc:
                exclusions.append({"id": rid, "reason": str(exc)})
    clean_test, dropped, seen = [], [], {r["graph"]["structure_fingerprint"] for r in real if r["split"] in ("train", "val")}
    for r in real:
        if r["split"] != "test":
            continue
        fp = r["graph"]["structure_fingerprint"]
        if fp in seen:
            dropped.append(r["id"])
        else:
            clean_test.append(r["id"])
            seen.add(fp)
    pools = {}
    for short, group in (("frequency", "frequency_single"), ("elda", "elda_single")):
        available = [r["id"] for r in rows if r["source"] == group]
        pools[short + "_all"] = available
        pools[short + "_pi"] = [rid for rid in old_ids[group] if rid in set(available)]
        priority = available.copy()
        random.Random(20261103).shuffle(priority)
        assert len(priority) >= 256
        pools[short + "_256"] = sorted(priority[:256])
    write(OUT / "pool_ids.json", pools)
    write(OUT / "cohort.json", {"test_ids": clean_test, "removed_test_ids": dropped})
    write(OUT / "construction_audit.json", {"counts": dict(counts), "pool_counts": {k: len(v) for k, v in pools.items()}, "exclusions": exclusions})
    with (OUT / "rows.jsonl").open("w") as handle:
        for row in [*real, *rows]:
            handle.write(json.dumps(row) + "\n")
    status("built", counts=dict(counts), test_cases=len(clean_test))


def label_one(row):
    if row["source"] == "real":
        log = (old.OUT / "labels" / row["id"] / "label.log").read_text()
        total = float(re.search(r"^ELDA_TOTAL_HPWL_UM (\S+)$", log, re.M)[1])
        return {**row, "total_hpwl_um": total}
    folder = OUT / "labels" / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "label.json"
    identity = {"netlist_sha256": sha(row["netlist"]), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    if target.exists():
        record = read(target)
        assert record["input_identity"] == identity
        return {**row, **record}
    # Label placement only. No artificial clocks, power, or timing eligibility needed.
    tcl = pd.PLACE_TCL.format(platform=pd.PLATFORM, netlist=row["netlist"]).split("source " + str(pd.PLATFORM) + "/setRC.tcl")[0] + "exit\n"
    (folder / "label.tcl").write_text(tcl)
    proc = subprocess.run([pd.OPENROAD, "-no_init", "-threads", "1", "-exit", str(folder / "label.tcl")],
                          capture_output=True, text=True, timeout=900)
    log = proc.stdout + proc.stderr
    (folder / "label.log").write_text(log)
    if proc.returncode or "[ERROR" in log or "Error:" in log:
        raise RuntimeError(row["id"] + " OpenROAD placement failure")
    record = {"input_identity": identity, **{task: float(re.search(r"^" + key + r" (\S+)$", log, re.M)[1])
                                            for task, key in (("internal_hpwl_um", "ELDA_INTERNAL_HPWL_UM"), ("total_hpwl_um", "ELDA_TOTAL_HPWL_UM"))}}
    write(target, record)
    return {**row, **record}


def label(workers):
    freeze()
    rows = load_jsonl(OUT / "rows.jsonl")
    labeled, failed = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(label_one, r): r["id"] for r in rows}
        for future in as_completed(futures):
            try:
                labeled[futures[future]] = future.result()
            except Exception as exc:
                failed[futures[future]] = repr(exc)
            if (len(labeled) + len(failed)) % 200 == 0:
                status("labeling", completed=len(labeled), failed=len(failed), planned=len(rows))
    write(OUT / "label_failures.json", failed)
    assert not failed, "Placement failures require review before training"
    with (OUT / "dataset.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(labeled[row["id"]]) + "\n")
    original = {r["id"]: r for r in load_jsonl(old.OUT / "dataset.jsonl")}
    assert all(row["internal_hpwl_um"] == original[rid]["internal_hpwl_um"] for rid, row in labeled.items() if rid in original)
    import numpy as np
    distributions = {}
    for name, ids in read(OUT / "pool_ids.json").items():
        values = [labeled[rid]["internal_hpwl_um"] for rid in ids]
        distributions[name] = {"n": len(values), "zero": sum(v == 0 for v in values), "ge200": sum(v >= 200 for v in values),
                               "ge400": sum(v >= 400 for v in values), "quantiles": np.quantile(values, [0, .1, .5, .9, 1]).tolist()}
    write(OUT / "coverage.json", distributions)
    write(OUT / "label_audit.json", {"dataset_sha256": sha(OUT / "dataset.jsonl"), "rows": len(rows), "failed": failed, "shared_labels_reproduce_original": True})
    status("labels_complete", distributions=distributions)
    print(json.dumps(distributions, indent=2), flush=True)


def data(task):
    from train_downstream import tensors_from_rows
    rows = load_jsonl(OUT / "dataset.jsonl")
    items, cells, pins = tensors_from_rows([{**r, "max_arrival_ns": r[task]} for r in rows], load_specs())
    by_id = {r["id"]: r for r in items}
    # Preserve the original exact base and extra-real membership, not just budgets.
    _, _, original_base, original_val, _, original_groups = old.data(task)
    base = [by_id[r["id"]] for r in original_base]
    val = [by_id[r["id"]] for r in original_val]
    test = [by_id[rid] for rid in read(OUT / "cohort.json")["test_ids"]]
    groups = {g: [by_id[rid] for rid in ids] for g, ids in read(OUT / "pool_ids.json").items()}
    groups["real_only"] = []
    groups["extra_real"] = [by_id[r["id"]] for r in original_groups["extra_real"]]
    assert len(base) == 64 and len(groups["extra_real"]) == 256
    return cells, pins, base, val, test, groups


def configure():
    pd.OUT, pd.TASKS, pd.GROUPS, pd.data, pd.freeze = OUT, TASKS, GROUPS, data, freeze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "label", "fit", "evaluate", "run"))
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    configure()
    if args.command in ("build", "run"):
        build()
    if args.command in ("label", "run"):
        label(args.workers)
    if args.command in ("fit", "run"):
        pd.fit_all(args.workers)
    if args.command in ("evaluate", "run"):
        pd.evaluate()


if __name__ == "__main__":
    main()
