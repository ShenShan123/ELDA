"""Frozen-netlist dynamic-power augmentation experiment, with explicit uW units.

Reuses the timing study's graph representation, predictor and fitting function.
No generator calls and no modification of the original data or timing results.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write, write_csv
from build_downstream import load_jsonl, load_specs

SOURCE = HERE / "run_20261025"
OUT = HERE / "run_20261027_power"
LIBERTY = Path("/opt/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib")
GROUPS = ("real_only", "real_stitch", "frequency_stitch", "elda_stitch", "extra_real")
SEEDS = (0, 1, 2)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status(stage, **extra):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **extra})


def netlist_identity(row):
    return {"id": row["id"], "netlist": row["netlist"], "sha256": sha(row["netlist"]),
            "timing_setup_sha256": sha(Path(row["netlist"]).with_name("label.tcl"))}


def original_sources_match():
    frozen = read(OUT / "frozen_protocol.json")["source_sha256"]
    changes = read(OUT / "implementation_changes.json") if (OUT / "implementation_changes.json").exists() else None
    for path, expected in frozen.items():
        actual = sha(path)
        if actual == expected:
            continue
        if not (path == str(Path(__file__)) and changes and changes["frozen_script_sha256"] == expected
                and changes["current_script_sha256"] == actual and changes["before_any_test_scoring"]):
            return False
    return True


def freeze():
    OUT.mkdir(exist_ok=True)
    original = read(SOURCE / "dataset/frozen_protocol.json")
    config = {**original["predictor"], "real_budgets": [64]}
    rows = load_jsonl(SOURCE / "dataset/dataset.jsonl")
    with ThreadPoolExecutor(max_workers=12) as pool:
        inputs = list(pool.map(netlist_identity, rows))
    netlist_manifest_hash = __import__("hashlib").sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    protocol = {
        "name": "ELDA frozen-pool dynamic-power prediction augmentation",
        "client_date": "2026-10-27", "exploratory": True,
        "prior_observation": "Timing-study outcomes and a six-netlist power-label feasibility pilot were observed; no power-predictor outcomes observed at freeze.",
        "generator_policy": "No training, no new sampling; reuse exact primary-study netlists and graph features.",
        "label": {"tool": "/usr/bin/sta", "liberty": str(LIBERTY), "liberty_sha256": sha(LIBERTY),
                  "corner": "typical", "virtual_clock_period_ns": 100.0, "input_activity_transitions_per_cycle": 0.1,
                  "input_duty": 0.5, "input_arrival_ns": 0.0, "input_slew_ns": 0.02, "output_load_fF": 5.0,
                  "parasitics": "none", "optimization": "none", "primary_target": "internal_power + switching_power",
                  "reported_unit": "uW", "tool_report_unit": "W", "scope": "Vectorless, pre-layout Liberty-model estimate under fixed activity assumptions; not workload-measured or routed power."},
        "predictor": config, "parameter_count_expected": 81521, "augmentation_count": 256,
        "augmentation_batch_fraction": 0.5, "controls": list(GROUPS), "seeds": list(SEEDS),
        "expected_GNN_fits": 15, "additional_baselines": ["SimpleRidge", "CellCountRidge"],
        "simple_ridge": "Same static graph/type/size features and fixed alpha=1 as timing study.",
        "cell_count_ridge": "Raw per-cell-type counts, fixed alpha=1; scale using base-real training data only.",
        "primary_comparison": "ELDA minus real-only test MAE", "secondary_comparisons": ["frequency_stitch", "real_stitch", "extra_real"],
        "evaluation_policy": "Fit all 15 predeclared GNNs and save completion marker before computing test scores. No mixture or seed search.",
        "bootstrap": {"replicates": 5000, "seed": 20261027, "unit": "held-out family", "delta": "ELDA minus control; negative favors ELDA",
                      "scope": "Conditional on fixed candidate pools and three observed training seeds; no multiple-comparison adjustment."},
        "label_QA": "Six fixed cases, each at activity 0/0.1/0.2: nonnegative finite powers, component sum, zero dynamic at zero activity, approximately doubled dynamic at doubled activity.",
        "source_sha256": {str(p): sha(p) for p in (SOURCE / "dataset/dataset.jsonl", SOURCE / "dataset/frozen_protocol.json",
                           HERE / "train_downstream.py", HERE / "build_downstream.py", Path(__file__))},
        "netlist_manifest_sha256": netlist_manifest_hash,
        "limitations": ["ELDA and Frequency original component pools have different diversity (103 vs 39 used subcircuits).",
                        "New power target uses the same held-out families as the previous timing study, not a new independent confirmation population.",
                        "Results apply to one library, fixed activity/loading assumptions and bounded stitched circuits."],
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        old = read(target)
        if protocol["source_sha256"][str(Path(__file__))] != old["source_sha256"][str(Path(__file__))]:
            assert original_sources_match(), "Unrecorded implementation change"
            protocol["source_sha256"][str(Path(__file__))] = old["source_sha256"][str(Path(__file__))]
        assert {k: v for k, v in old.items() if k != "created_utc"} == protocol, "Frozen protocol/source mismatch"
    else:
        write(OUT / "netlist_manifest.json", inputs)
        write(target, {**protocol, "created_utc": now()})
    return read(target)


def parse_power(log):
    errors = [s for s in log.splitlines() if re.search(r"\bError(?:\s|:)", s)]
    if errors:
        raise ValueError("OpenSTA errors: " + " | ".join(errors))
    assert "Power (Watts)" in log, "Unverified power unit"
    lines = [line.split() for line in log.splitlines() if line.startswith("Total ")]
    assert len(lines) == 1, "Expected one total power row"
    values = [float(x) for x in lines[0][1:5]]
    assert all(math.isfinite(x) and x >= 0 for x in values), "Non-finite/negative power"
    internal, switching, leakage, total = values
    assert math.isclose(sum(values[:3]), total, rel_tol=2e-7, abs_tol=1e-18), "Power components do not sum"
    return {"internal_power_uW": internal * 1e6, "switching_power_uW": switching * 1e6,
            "leakage_power_uW": leakage * 1e6, "total_power_uW": total * 1e6,
            "dynamic_power_uW": (internal + switching) * 1e6}


def label_one(row, activity=0.1, quality=False):
    folder = OUT / ("label_quality" if quality else "labels") / row["id"]
    if quality:
        folder /= f"activity_{activity:g}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "label.json"
    expected = {"netlist_sha256": sha(row["netlist"]), "activity": activity,
                "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    if target.exists():
        record = read(target)
        assert record["input_identity"] == expected
        return record
    setup_path = Path(row["netlist"]).with_name("label.tcl")
    setup = setup_path.read_text().split("report_units")[0]
    assert "-period 100.0" in setup and "set_load 5.0" in setup and "set_input_transition 0.02" in setup
    tcl = folder / "power.tcl"
    tcl.write_text(setup + f"set_power_activity -input -activity {activity:.12g} -duty 0.5\nreport_power -digits 10\nexit\n")
    started = time.monotonic()
    run = subprocess.run(["/usr/bin/sta", "-exit", str(tcl)], capture_output=True, text=True, timeout=60)
    log = run.stdout + run.stderr
    (folder / "power.log").write_text(log)
    assert run.returncode == 0, f"OpenSTA return code {run.returncode}: {row['id']}"
    record = {"id": row["id"], "input_identity": expected, "seconds": time.monotonic() - started,
              "returncode": run.returncode, "unit": "uW", **parse_power(log)}
    write(target, record)
    return record


def label_all(workers):
    freeze()
    rows = load_jsonl(SOURCE / "dataset/dataset.jsonl")
    status("labeling", planned=len(rows))
    started, labels = time.monotonic(), {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(label_one, row): row["id"] for row in rows}
        for future in as_completed(futures):
            record = future.result()
            labels[record["id"]] = record
            if len(labels) % 128 == 0:
                status("labeling", completed=len(labels), planned=len(rows))
                print(json.dumps({"labels": len(labels), "total": len(rows)}), flush=True)
    dataset = OUT / "dataset.jsonl"
    with dataset.open("w") as handle:
        for row in rows:
            keep = {k: row[k] for k in ("id", "source", "split", "family", "family_sources", "netlist", "recipe", "graph")}
            handle.write(json.dumps({**keep, **labels[row["id"]]}) + "\n")
    checks = []
    ids = [f"{group}_{i:04d}" for group in ("real_test", "elda_stitch", "frequency_stitch") for i in range(2)]
    indexed = {r["id"]: r for r in rows}
    for sid in ids:
        powers = {a: label_one(indexed[sid], a, quality=True) for a in (0.0, 0.1, 0.2)}
        zero, normal, twice = (powers[a]["dynamic_power_uW"] for a in (0.0, 0.1, 0.2))
        assert abs(zero) < 1e-12
        assert math.isclose(twice, 2 * normal, rel_tol=2e-6, abs_tol=1e-10)
        assert math.isclose(powers[0.0]["leakage_power_uW"], powers[0.2]["leakage_power_uW"], rel_tol=2e-6, abs_tol=1e-10)
        assert math.isclose(normal, labels[sid]["dynamic_power_uW"], rel_tol=1e-10, abs_tol=1e-12)
        checks.append({"id": sid, "zero_dynamic_uW": zero, "normal_dynamic_uW": normal,
                       "twice_dynamic_uW": twice, "passed": True})
    audit = {"planned": len(rows), "successful": len(labels), "failed": 0, "unit": "uW",
             "groups": dict(Counter(r["source"] + ":" + r["split"] for r in rows)),
             "elapsed_seconds_including_quality_checks": time.monotonic() - started,
             "quality_checks": checks, "dataset_sha256": sha(dataset),
             "source_timing_dataset_unchanged": sha(SOURCE / "dataset/dataset.jsonl") == read(OUT / "frozen_protocol.json")["source_sha256"][str(SOURCE / "dataset/dataset.jsonl")]}
    assert audit["source_timing_dataset_unchanged"]
    write(OUT / "label_audit.json", audit)
    status("labels_complete", completed=len(labels), quality_checks_passed=len(checks))
    print(json.dumps({"labels_complete": len(labels), "quality_passed": len(checks)}), flush=True)


def data():
    import numpy as np
    from train_downstream import select_unique_extra, tensors_from_rows
    rows = load_jsonl(OUT / "dataset.jsonl")
    # The reused serializer's historical target key is only an in-memory API
    # adapter. All y values are dynamic power in uW; no timing labels are read.
    adapted = [{**r, "max_arrival_ns": r["dynamic_power_uW"]} for r in rows]
    items, cells, pins = tensors_from_rows(adapted, load_specs())
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    extra = select_unique_extra(real)
    indexed = {r["id"]: r for r in rows}
    for item in items:
        item["cell_counts"] = np.asarray([indexed[item["id"]]["graph"]["histogram"].get(c, 0) for c in cells], dtype=float)
    assert len(real) == 765 and len(val) == 192 and len(test) == 256
    assert len({r["family"] for r in test}) == 27
    assert not ({r["family"] for r in real} & {r["family"] for r in val + test})
    assert not ({r["family"] for r in val} & {r["family"] for r in test})
    base_ids = {r["fingerprint"] for r in real[:256]}
    assert not (base_ids & {r["fingerprint"] for r in extra})
    groups = {g: ([] if g == "real_only" else extra if g == "extra_real" else [r for r in items if r["source"] == g]) for g in GROUPS}
    assert all(len(v) == (0 if g == "real_only" else 256) for g, v in groups.items())
    return rows, items, cells, pins, real[:64], val, test, groups


def rename_units(obj):
    if isinstance(obj, dict):
        return {k.replace("_ns", "_uW"): rename_units(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rename_units(v) for v in obj]
    return obj


def fit_job(group, seed):
    import torch
    from train_downstream import fit_gnn
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _, _, cells, pins, base, val, _, groups = data()
    protocol = read(OUT / "frozen_protocol.json")
    checkpoint = OUT / "training" / f"R64_{group}_seed{seed}.pt"
    metadata = checkpoint.with_suffix(".metadata.json")
    if metadata.exists():
        result = read(metadata)
        assert result["dataset_sha256"] == sha(OUT / "dataset.jsonl")
        assert result["protocol_sha256"] == sha(OUT / "frozen_protocol.json")
        assert result["checkpoint_sha256"] == sha(checkpoint)
        return result
    _, _, _, _, meta = fit_gnn(base, groups[group], val, protocol["predictor"], len(cells), len(pins), seed, checkpoint)
    assert meta["parameter_count"] == protocol["parameter_count_expected"]
    write(checkpoint.with_suffix(".trace.json"), rename_units(read(checkpoint.with_suffix(".trace.json"))))
    obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    obj["label_unit"] = "uW"
    obj["target"] = "dynamic_power=internal+switching"
    torch.save(obj, checkpoint)
    result = {"real_budget": 64, "group": group, "model": "PinGNN", "seed": seed,
              **rename_units(meta), "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha(checkpoint),
              "dataset_sha256": sha(OUT / "dataset.jsonl"), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    write(metadata, result)
    return result


def fit_all(workers):
    freeze()
    assert read(OUT / "label_audit.json")["dataset_sha256"] == sha(OUT / "dataset.jsonl")
    status("training", completed=0, planned=15)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fit_job, group, seed) for group in GROUPS for seed in SEEDS]
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            status("training", completed=len(records), planned=15, last_fit={k: record[k] for k in ("group", "seed", "validation_MAE_uW", "selected_step")})
            print(json.dumps({"fit_complete": len(records), **record}), flush=True)
    assert len(records) == 15
    write(OUT / "training_complete.json", {"completed_utc": now(), "count": 15,
          "dataset_sha256": sha(OUT / "dataset.jsonl"), "protocol_sha256": sha(OUT / "frozen_protocol.json"), "fits": records})
    status("training_complete", completed=15)


def evaluate():
    import numpy as np
    import torch
    from train_downstream import Predictor, fit_ridge, metrics, predict
    torch.set_num_threads(2)
    complete = read(OUT / "training_complete.json")
    assert complete["count"] == 15 and complete["dataset_sha256"] == sha(OUT / "dataset.jsonl")
    rows, items, cells, pins, base, val, test, groups = data()
    config = read(OUT / "frozen_protocol.json")["predictor"]
    y = np.asarray([r["y"] for r in test])
    families = [r["family"] for r in test]
    results, predictions = [], []
    def record(group, name, seed, values, meta):
        results.append({"real_budget": 64, "group": group, "model": name, "seed": seed,
                        **rename_units(metrics(y, values, families)), **meta})
        for sample, value in zip(test, values):
            predictions.append({"real_budget": 64, "group": group, "model": name, "seed": seed,
                                "id": sample["id"], "family": sample["family"], "y_uW": sample["y"], "prediction_uW": float(value)})
    for group in GROUPS:
        for seed in SEEDS:
            path = OUT / "training" / f"R64_{group}_seed{seed}.pt"
            meta = read(path.with_suffix(".metadata.json"))
            assert sha(path) == meta["checkpoint_sha256"]
            obj = torch.load(path, map_location="cpu", weights_only=False)
            assert obj["label_unit"] == "uW"
            model = Predictor(len(cells), len(pins), config["hidden"], config["layers"])
            model.load_state_dict(obj["model"])
            values = predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])
            record(group, "PinGNN", seed, values, meta)
        ridge = fit_ridge(base, groups[group])
        record(group, "SimpleRidge", -1, ridge(test), {})
        counted = lambda rs: [{**r, "simple": r["cell_counts"]} for r in rs]
        ridge = fit_ridge(counted(base), counted(groups[group]))
        record(group, "CellCountRidge", -1, ridge(counted(test)), {})
    # Unit-consistent, named results; the original trainer's ns/ps writers are
    # deliberately not called for this task.
    write(OUT / "results.json", results)
    fields = sorted({k for r in results for k in r})
    write_csv(OUT / "per_seed.csv", [{k: r.get(k) for k in fields} for r in results])
    write_csv(OUT / "test_predictions.csv", predictions)
    summary = []
    for group in GROUPS:
        for name in ("PinGNN", "SimpleRidge", "CellCountRidge"):
            part = [r for r in results if r["group"] == group and r["model"] == name]
            a = np.asarray([r["MAE_uW"] for r in part])
            summary.append({"real_budget": 64, "group": group, "model": name, "seeds": len(part),
                            "MAE_uW_mean": float(a.mean()), "MAE_uW_seed_SD": float(a.std(ddof=1)) if len(a) > 1 else 0.,
                            "family_macro_MAE_uW_mean": float(np.mean([r["family_macro_MAE_uW"] for r in part])),
                            "R2_mean": float(np.mean([r["R2"] for r in part])),
                            "Spearman_mean": float(np.mean([r["Spearman"] for r in part]))})
    write_csv(OUT / "summary.csv", summary)
    ids = [r["id"] for r in test]
    family_names = sorted(set(families))
    indices = [np.flatnonzero(np.asarray(families) == f) for f in family_names]
    rng = np.random.default_rng(20261027)
    draws = rng.integers(0, len(indices), size=(5000, len(indices)))
    counts = np.asarray([len(ix) for ix in indices])
    err = {}
    for group in GROUPS:
        array = []
        for seed in SEEDS:
            records = {r["id"]: r for r in predictions if r["group"] == group and r["model"] == "PinGNN" and r["seed"] == seed}
            assert set(records) == set(ids)
            array.append([abs(records[s]["prediction_uW"] - records[s]["y_uW"]) for s in ids])
        err[group] = np.asarray(array)
    comparisons, seed_deltas = [], []
    for control in ("real_only", "frequency_stitch", "real_stitch", "extra_real"):
        delta = err["elda_stitch"].mean(0) - err[control].mean(0)
        sums = np.asarray([delta[ix].sum() for ix in indices])
        boot = sums[draws].sum(1) / counts[draws].sum(1)
        lo, hi = np.quantile(boot, [.025, .975])
        comparisons.append({"control": control, "ELDA_MAE_uW": float(err["elda_stitch"].mean()),
                            "control_MAE_uW": float(err[control].mean()), "ELDA_minus_control_uW": float(delta.mean()),
                            "MAE_reduction_percent": float(-100 * delta.mean() / err[control].mean()),
                            "family_CI95_low_uW": float(lo), "family_CI95_high_uW": float(hi),
                            "improved_seeds": int((err["elda_stitch"].mean(1) < err[control].mean(1)).sum())})
        for seed in SEEDS:
            ours, other = err["elda_stitch"][seed].mean(), err[control][seed].mean()
            seed_deltas.append({"control": control, "seed": seed, "ELDA_MAE_uW": float(ours), "control_MAE_uW": float(other),
                                "ELDA_minus_control_uW": float(ours - other), "MAE_reduction_percent": float(100 * (other - ours) / other)})
    write_csv(OUT / "paired_comparisons.csv", comparisons)
    write_csv(OUT / "per_seed_deltas.csv", seed_deltas)
    distribution = []
    for source, split in sorted({(r["source"], r["split"]) for r in rows}):
        subset = [r for r in rows if r["source"] == source and r["split"] == split]
        values = np.asarray([r["dynamic_power_uW"] for r in subset])
        distribution.append({"source": source, "split": split, "n": len(subset), "dynamic_uW_mean": float(values.mean()),
                             "dynamic_uW_std": float(values.std()), "dynamic_uW_min": float(values.min()),
                             "dynamic_uW_median": float(np.median(values)), "dynamic_uW_max": float(values.max()),
                             "mean_leakage_fraction": float(np.mean([r["leakage_power_uW"] / max(r["total_power_uW"], 1e-20) for r in subset]))})
    write_csv(OUT / "label_distributions.csv", distribution)
    checks = {"label_count": len(rows), "fits": 15, "test_samples": len(test), "test_families": len(family_names),
              "GNN_prediction_rows": sum(r["model"] == "PinGNN" for r in predictions),
              "all_prediction_rows": len(predictions), "units": "uW", "test_scoring_after_all_fits": True,
              "training_complete_sha256": sha(OUT / "training_complete.json"),
              "original_inputs_unchanged": original_sources_match(),
              "all_splits_have_positive_target_variance": all(r["dynamic_uW_std"] > 0 for r in distribution),
              "CI_scope": read(OUT / "frozen_protocol.json")["bootstrap"]["scope"]}
    assert checks["original_inputs_unchanged"] and checks["GNN_prediction_rows"] == 3840
    assert checks["all_splits_have_positive_target_variance"]
    write(OUT / "integrity_checks.json", checks)
    plot(summary)
    status("complete", fits=15, labels=len(rows), summary=str(OUT / "summary.csv"))
    print(json.dumps({"summary": summary, "paired_comparisons": comparisons}, indent=2), flush=True)


def plot(summary):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vals = {r["group"]: r for r in summary if r["model"] == "PinGNN"}
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.bar(np.arange(5), [vals[g]["MAE_uW_mean"] for g in GROUPS],
           yerr=[vals[g]["MAE_uW_seed_SD"] for g in GROUPS], capsize=4,
           color=["#89949f", "#89949f", "#89949f", "#2878b5", "#669a81"])
    ax.set_xticks(np.arange(5), ["Real only", "+ Real stitch", "+ Frequency", "+ ELDA", "+ Extra real"], rotation=20, ha="right")
    ax.set_ylabel("Held-out real test dynamic-power MAE (µW)")
    ax.set_title("64 real labels; fixed predictor and 5,000 updates")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .02, "3 seeds; error bars: seed SD. Vectorless pre-layout power; fixed input activity.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(OUT / "dynamic_power_mae.pdf")
    fig.savefig(OUT / "dynamic_power_mae.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("freeze", "label", "fit", "evaluate", "run"))
    p.add_argument("--label-workers", type=int, default=4)
    p.add_argument("--fit-workers", type=int, default=3)
    args = p.parse_args()
    if args.command == "freeze":
        freeze()
    if args.command in ("label", "run"):
        label_all(args.label_workers)
    if args.command in ("fit", "run"):
        fit_all(args.fit_workers)
    if args.command in ("evaluate", "run"):
        evaluate()


if __name__ == "__main__":
    main()
