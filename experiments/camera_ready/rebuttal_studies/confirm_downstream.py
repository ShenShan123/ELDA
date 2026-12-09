"""One label-blind, disjoint-partition confirmation for two frozen studies."""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import random
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, HF, read, sha, write, write_csv
from activity_labels import OUT as ACT, simulate, LIBERTY
from build_downstream import load_jsonl, load_specs, stitch_graph
from power_downstream import OUT as POWER, parse_power
from stitch_sta_pilot import library_cells, read_module

OUT = HERE / "run_20261027_confirmation"
OLD = HERE / "run_20261025"


def status(stage, **extra):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), **extra})


def build():
    assert (OUT / "frozen_protocol.json").exists()
    assert (OUT / "source_pool/summary.json").exists(), "Wait for source export to complete"
    if (OUT / "cohort.jsonl").exists():
        return
    old = load_jsonl(OLD / "dataset/dataset.jsonl")
    fingerprints = {r["graph"]["structure_fingerprint"] for r in old}
    previous_sources = set()
    for row in old:
        if row["source"] == "real":
            for component in read(row["recipe"])["components"]:
                if component.get("source_graph"):
                    previous_sources.add(component["source_graph"])
    train_val_families = {r["family"] for r in old if r["split"] in ("train", "val")}
    with (HF / "manifests/design_inventory.csv").open(newline="") as handle:
        train_val_families |= {r["Base family"] for r in csv.DictReader(handle) if r["Split"] in ("train", "val")}
    known, sequential = library_cells(LIBERTY)
    specs = load_specs()
    rng = random.Random(20261031)
    cohort, rejected = [], []
    seen = set(fingerprints)
    for entry in load_jsonl(OUT / "source_pool/real_manifest.jsonl"):
        if len(cohort) == 256:
            break
        assert entry["split"] == "test" and entry["family"] not in train_val_families
        if entry["source_graph"] in previous_sources:
            rejected.append({"source_graph": entry["source_graph"], "reason": "previously_used_source"})
            continue
        module = read_module(entry["path"], known, sequential)
        module["provenance"] = entry
        sid = f"confirmation_{len(cohort):04d}"
        directory = OUT / "circuits" / sid
        directory.mkdir(parents=True, exist_ok=True)
        graph, recipe = stitch_graph([module], directory / "design.v", specs, rng, 64)
        signature = graph["structure_fingerprint"]
        if signature in seen:
            rejected.append({"source_graph": entry["source_graph"], "reason": "previous_or_confirmation_WL_collision"})
            continue
        seen.add(signature)
        write(directory / "recipe.json", recipe)
        cohort.append({"id": sid, "source": "real", "split": "confirmation", "family": entry["family"],
                       "source_graph": entry["source_graph"], "netlist": str(directory / "design.v"),
                       "netlist_sha256": sha(directory / "design.v"), "graph": graph})
    assert len(cohort) >= 128, f"Only {len(cohort)} unique new partitions; minimum128 frozen"
    with (OUT / "cohort.jsonl").open("w") as handle:
        for r in cohort:
            handle.write(json.dumps(r) + "\n")
    write(OUT / "construction_audit.json", {"n": len(cohort), "family_n": len({r["family"] for r in cohort}),
          "family_counts": dict(Counter(r["family"] for r in cohort)), "rejections": rejected,
          "disjoint_from_old_source_paths": all(r["source_graph"] not in previous_sources for r in cohort),
          "disjoint_from_old_WL_fingerprints": all(r["graph"]["structure_fingerprint"] not in fingerprints for r in cohort),
          "cohort_sha256": sha(OUT / "cohort.jsonl"), "source_export_summary": read(OUT / "source_pool/summary.json"),
          "implementation_sha256": {str(p): sha(p) for p in (Path(__file__), HERE / "prepare_real_pool.py", HERE / "build_downstream.py")}})
    status("cohort_frozen", n=len(cohort), families=len({r["family"] for r in cohort}))


def freeze_choices():
    activity = read(ACT / "validation_selection.json")
    transfer = read(POWER / "transfer_search/validation_selection.json")
    fits = []
    for group in ("real_only", "elda_stitch", "frequency_stitch", "real_stitch", "extra_real"):
        count = next(r["augmentation_per_batch"] for r in activity["selected"] if r["group"] == group and r["model"] == "PinGNN")
        for seed in (0, 1, 2):
            a = next(r for r in activity["fits"] if r["group"] == group and r["augmentation_per_batch"] == count and r["seed"] == seed)
            fits.append({"task": "activity", "group": group, "seed": seed, "checkpoint_path": a["checkpoint_path"],
                         "checkpoint_sha256": a["checkpoint_sha256"], "augmentation_per_batch": count})
            if group in ("real_only", "extra_real"):
                b = read(POWER / "training" / f"R64_{group}_seed{seed}.metadata.json")
                n = None
            else:
                n = next(r["pretraining_updates"] for r in transfer["selected"] if r["group"] == group)
                b = next(r for r in transfer["fits"] if r["group"] == group and r["pretraining_updates"] == n and r["seed"] == seed)
            fits.append({"task": "power", "group": group, "seed": seed, "checkpoint_path": b["checkpoint_path"],
                         "checkpoint_sha256": b["checkpoint_sha256"], "pretraining_updates": n})
    assert len(fits) == 30
    for fit in fits:
        assert sha(fit["checkpoint_path"]) == fit["checkpoint_sha256"]
    files = (OUT / "frozen_protocol.json", OUT / "cohort.jsonl", ACT / "validation_selection.json",
             POWER / "transfer_search/validation_selection.json", Path(__file__), ACT / "nangate45_behavioral.v",
             HERE / "activity_labels.py", HERE / "train_downstream.py")
    obj = {"cohort_n": read(OUT / "construction_audit.json")["n"], "fits": fits,
           "source_sha256": {str(p): sha(p) for p in files}, "before_confirmation_labeling": True}
    path = OUT / "selection_refs.json"
    if path.exists():
        assert read(path) == obj
    else:
        write(path, obj)
    return obj


def label_one(row):
    directory = OUT / "labels" / row["id"]
    directory.mkdir(parents=True, exist_ok=True)
    refs_sha = sha(OUT / "selection_refs.json")
    if (directory / "labels.json").exists():
        result = read(directory / "labels.json")
        assert result["selection_refs_sha256"] == refs_sha and result["netlist_sha256"] == sha(row["netlist"])
        return result
    seed = int(hashlib.sha256(("activity-confirm-v1:20261031:" + row["id"]).encode()).hexdigest()[:16], 16)
    activity = simulate(Path(row["netlist"]), directory / "activity", seed=seed)
    tcl = f'''read_liberty {{{LIBERTY}}}
read_verilog {{{row['netlist']}}}
link_design rebuttal_stitch
create_clock -name virtual_io -period 100.0
set_input_delay 0.0 -clock virtual_io [all_inputs]
set_output_delay 0.0 -clock virtual_io [all_outputs]
set_input_transition 0.02 [all_inputs]
set_load 5.0 [all_outputs]
set_power_activity -input -activity 0.1 -duty 0.5
report_power -digits 10
exit
'''
    script = directory / "power.tcl"
    script.write_text(tcl)
    run = subprocess.run(["/usr/bin/sta", "-exit", str(script)], capture_output=True, text=True, timeout=60)
    (directory / "power.log").write_text(run.stdout + run.stderr)
    assert run.returncode == 0
    power = parse_power(run.stdout + run.stderr)
    result = {"id": row["id"], "activity": activity, "power": power,
              "selection_refs_sha256": refs_sha, "netlist_sha256": sha(row["netlist"])}
    write(directory / "labels.json", result)
    return result


def label(workers):
    freeze_choices()
    cohort = load_jsonl(OUT / "cohort.jsonl")
    records = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(label_one, row) for row in cohort]
        for i, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records[record["id"]] = record
            if i % 32 == 0:
                status("labeling", completed=i, planned=len(cohort))
                print({"confirmation_labels": i, "planned": len(cohort)}, flush=True)
    with (OUT / "dataset.jsonl").open("w") as handle:
        for row in cohort:
            handle.write(json.dumps({**row, **records[row["id"]]}) + "\n")
    write(OUT / "label_audit.json", {"n": len(cohort), "successes_both_tasks": len(records),
          "selection_refs_sha256": sha(OUT / "selection_refs.json"), "dataset_sha256": sha(OUT / "dataset.jsonl")})
    status("labels_complete", n=len(cohort))


def evaluate():
    import numpy as np
    import torch
    from train_downstream import Predictor, tensors_from_rows, predict
    torch.set_num_threads(2)
    refs = read(OUT / "selection_refs.json")
    assert all(sha(p) == value for p, value in refs["source_sha256"].items())
    assert read(OUT / "label_audit.json")["dataset_sha256"] == sha(OUT / "dataset.jsonl")
    rows = load_jsonl(OUT / "dataset.jsonl")
    specs = load_specs()
    predictions, summary, errors = [], [], {}
    families = [r["family"] for r in rows]
    for task in ("activity", "power"):
        adapted = [{**r, "max_arrival_ns": r["activity"]["toggle_fraction"] if task == "activity" else r["power"]["dynamic_power_uW"]} for r in rows]
        items, cells, pins = tensors_from_rows(adapted, specs)
        y = np.asarray([r["y"] for r in items])
        for fit in (r for r in refs["fits"] if r["task"] == task):
            assert sha(fit["checkpoint_path"]) == fit["checkpoint_sha256"]
            obj = torch.load(fit["checkpoint_path"], map_location="cpu", weights_only=False)
            assert obj["label_unit"] == ("fraction" if task == "activity" else "uW")
            cfg = obj["config"]
            model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
            model.load_state_dict(obj["model"])
            values = predict(model, items, obj["scalers"], obj["ymean"], obj["ystd"])
            errors[task, fit["group"], fit["seed"]] = np.abs(values - y)
            for item, value in zip(items, values):
                predictions.append({"task": task, "unit": "fraction" if task == "activity" else "uW", "group": fit["group"],
                                    "seed": fit["seed"], "id": item["id"], "family": item["family"], "target": item["y"], "prediction": float(value)})
        for group in ("real_only", "real_stitch", "frequency_stitch", "elda_stitch", "extra_real"):
            values = np.asarray([errors[task, group, s].mean() for s in (0, 1, 2)])
            summary.append({"task": task, "unit": "fraction" if task == "activity" else "uW", "group": group,
                            "MAE_mean": float(values.mean()), "MAE_seed_SD": float(values.std(ddof=1)),
                            "display_MAE_mean": float(values.mean() * (100 if task == "activity" else 1)),
                            "display_unit": "percentage_points" if task == "activity" else "uW", "samples": len(rows)})
    write_csv(OUT / "test_predictions.csv", predictions)
    write_csv(OUT / "summary.csv", summary)
    names = sorted(set(families))
    indices = [np.flatnonzero(np.asarray(families) == name) for name in names]
    counts = np.asarray([len(ix) for ix in indices])
    draws = np.random.default_rng(20261031).integers(0, len(names), size=(5000, len(names)))
    comparisons = []
    for task in ("activity", "power"):
        ours = np.asarray([errors[task, "elda_stitch", seed] for seed in (0, 1, 2)])
        for group in ("real_only", "frequency_stitch", "real_stitch", "extra_real"):
            other = np.asarray([errors[task, group, seed] for seed in (0, 1, 2)])
            delta = ours.mean(0) - other.mean(0)
            sums = np.asarray([delta[ix].sum() for ix in indices])
            boot = sums[draws].sum(1) / counts[draws].sum(1)
            lo95, hi95 = np.quantile(boot, [.025, .975])
            lo975, hi975 = np.quantile(boot, [.0125, .9875])
            comparisons.append({"task": task, "control": group, "primary": group == "real_only",
                                "ELDA_MAE": float(ours.mean()), "control_MAE": float(other.mean()),
                                "ELDA_minus_control": float(delta.mean()), "MAE_reduction_percent": float(-100 * delta.mean() / other.mean()),
                                "family_CI95_low": float(lo95), "family_CI95_high": float(hi95),
                                "family_CI97p5_low": float(lo975), "family_CI97p5_high": float(hi975),
                                "improved_seeds": int((ours.mean(1) < other.mean(1)).sum()), "families": len(names), "samples": len(rows)})
    write_csv(OUT / "paired_comparisons.csv", comparisons)
    checks = {"prediction_sets": len(errors), "prediction_rows": len(predictions), "samples": len(rows), "families": len(names),
              "selection_refs_unchanged": all(sha(p) == value for p, value in refs["source_sha256"].items()),
              "choices_saved_before_labels": (OUT / "selection_refs.json").stat().st_mtime_ns < (OUT / "dataset.jsonl").stat().st_mtime_ns,
              "scope": "New disjoint partitions from original held-out families; not new-family confirmation. No confirmation-based tuning."}
    assert len(errors) == 30 and len(predictions) == 30 * len(rows)
    assert checks["selection_refs_unchanged"] and checks["choices_saved_before_labels"]
    write(OUT / "integrity_checks.json", checks)
    status("complete", n=len(rows), families=len(names))
    print({"summary": summary, "paired": comparisons}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("build", "label", "evaluate"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.command == "build":
        build()
    if args.command == "label":
        label(args.workers)
    if args.command == "evaluate":
        evaluate()


if __name__ == "__main__":
    main()
