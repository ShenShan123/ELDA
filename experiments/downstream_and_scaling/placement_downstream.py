"""Post-placement (physical-design) prediction augmentation on the frozen downstream netlists.

Each netlist is floorplanned and placed with OpenROAD (Nangate45), then labeled with
placement wirelength, wire-aware PI->PO arrival and wire-aware dynamic power.
Reuses the timing study's netlists, graph features, predictor and splits. No
generator calls; original data and results are not modified.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write, write_csv
from build_downstream import load_jsonl, load_specs

SOURCE = HERE / "run_20261025"
OUT = HERE / "run_20261030_placement"
PLATFORM = Path("/opt/OpenROAD-flow-scripts/flow/platforms/nangate45")
OPENROAD = "/usr/bin/openroad"
GROUPS = ("real_only", "real_stitch", "frequency_stitch", "elda_stitch", "extra_real")
SEEDS = (0, 1, 2)
COUNTS = (4, 8, 12)  # augmentation samples per batch of 16: 25/50/75%
TIES = {8: 0, 4: 1, 12: 2}  # prefer the original 50% on exact validation ties
TASKS = {
    "internal_hpwl_um": "Placed half-perimeter wirelength of cell-to-cell nets (um)",
    "total_hpwl_um": "Placed half-perimeter wirelength including I/O nets (um)",
    "placed_arrival_ps": "Max PI->PO arrival with placement-estimated wire parasitics (ps)",
    "placed_dynamic_power_uW": "Internal+switching power with placement-estimated wire parasitics (uW)",
}
PRIMARY = "internal_hpwl_um"

PLACE_TCL = """read_lef {platform}/lef/NangateOpenCellLibrary.tech.lef
read_lef {platform}/lef/NangateOpenCellLibrary.macro.mod.lef
read_liberty {platform}/lib/NangateOpenCellLibrary_typical.lib
read_verilog {netlist}
link_design rebuttal_stitch
set block [ord::get_db_block]
set dbu [expr double([$block getDbUnitsPerMicron])]
set area 0
foreach inst [$block getInsts] {{ set m [$inst getMaster]; set area [expr $area + double([$m getWidth]) * [$m getHeight]] }}
set core_side [expr max(8.0, sqrt($area / $dbu / $dbu / 0.5))]
set ios [llength [$block getBTerms]]
set space [expr max(2.0, (0.42 * $ios / 4.0 - $core_side) / 2.0 + 1.0)]
puts "ELDA_CORE_SPACE_UM $space"
set die [expr $core_side + 2 * $space]
initialize_floorplan -die_area "0 0 $die $die" -core_area "$space $space [expr $space + $core_side] [expr $space + $core_side]" -site FreePDK45_38x28_10R_NP_162NW_34O
source {platform}/make_tracks.tcl
place_pins -hor_layers metal3 -ver_layers metal2
global_placement -density 0.7
detailed_placement
check_placement
set internal 0
set total 0
foreach net [$block getNets] {{
  set xs {{}}; set ys {{}}
  foreach it [$net getITerms] {{ set xy [$it getAvgXY]; lappend xs [lindex $xy 1]; lappend ys [lindex $xy 2] }}
  set nb 0
  foreach bt [$net getBTerms] {{ set bb [$bt getBBox]; incr nb; lappend xs [expr ([$bb xMin]+[$bb xMax])/2]; lappend ys [expr ([$bb yMin]+[$bb yMax])/2] }}
  if {{[llength $xs] < 2}} continue
  set h [expr [tcl::mathfunc::max {{*}}$xs] - [tcl::mathfunc::min {{*}}$xs] + [tcl::mathfunc::max {{*}}$ys] - [tcl::mathfunc::min {{*}}$ys]]
  set total [expr $total + $h]
  if {{$nb == 0}} {{ set internal [expr $internal + $h] }}
}}
puts "ELDA_INSTANCES [llength [$block getInsts]]"
puts "ELDA_INTERNAL_HPWL_UM [expr $internal / $dbu]"
puts "ELDA_TOTAL_HPWL_UM [expr $total / $dbu]"
source {platform}/setRC.tcl
set_wire_rc -signal -layer metal3
estimate_parasitics -placement
create_clock -name virtual_io -period 100.0
set_input_delay 0.0 -clock virtual_io [all_inputs]
set_output_delay 0.0 -clock virtual_io [all_outputs]
set_input_transition 0.02 [all_inputs]
set_load 5.0 [all_outputs]
set paths [find_timing_paths -from [all_inputs] -to [all_outputs] -path_delay max]
if {{[llength $paths] == 0}} {{ puts "ELDA_LABEL_ERROR no_pi_po_path"; exit 2 }}
puts "ELDA_PLACED_ARRIVAL_NS [expr 100.0 - [get_property [lindex $paths 0] slack]]"
set_power_activity -input -activity 0.1 -duty 0.5
report_power -digits 10
exit
"""


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status(stage, **extra):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **extra})


def freeze():
    OUT.mkdir(exist_ok=True)
    original = read(SOURCE / "dataset/frozen_protocol.json")
    protocol = {
        "name": "ELDA frozen-pool post-placement prediction augmentation",
        "client_date": "2026-10-30", "exploratory": True,
        "prior_observation": "Timing, activity and power outcomes observed; one-netlist placement pilot (elda_stitch_0000) run for flow feasibility only. No placement-label predictor outcomes observed at freeze.",
        "generator_policy": "No training, no new sampling; reuse exact primary-study netlists and graph features.",
        "flow": {"tool": OPENROAD, "platform": str(PLATFORM), "utilization_percent": 50, "aspect_ratio": 1,
                 "core_space_um": "max(2, (0.42*IO_count/4 - core_side)/2 + 1): die perimeter sized to fit all I/O pins",
                 "minimum_core_side_um": 8,
                 "revision2": "Second pass: 26 tiny real netlists failed GPL-0130/0301/0302 (core of one or two rows); core side floored at 8 um for all netlists before any fit.",
                 "revision": "First labeling pass used core_space 2 um; 442/1981 netlists failed PPL-0024 (too many I/O pins for the die perimeter). Rule changed for all netlists before any predictor fit or outcome.",
                 "pins": "place_pins metal3/metal2", "global_placement_density": 0.7, "detailed_placement": True,
                 "wire_rc": "ORFS nangate45 setRC.tcl; signal layer metal3; estimate_parasitics -placement",
                 "timing_constraints": "same virtual clock, input delay/slew and output load as the timing study",
                 "power_activity": "input activity 0.1, duty 0.5",
                 "scope": "Placement-level labels without routing, CTS or optimization; one library."},
        "tasks": TASKS, "primary_task": PRIMARY,
        "predictor": {**original["predictor"], "real_budgets": [64]}, "parameter_count_expected": 81521,
        "augmentation_pool_size": 256, "augmentation_per_batch_grid": list(COUNTS), "groups": list(GROUPS), "seeds": list(SEEDS),
        "selection": "Per task and group, augmentation ratio chosen by mean real-validation MAE over 3 seeds, before any test scoring.",
        "primary_comparison": "ELDA minus real-only test MAE on the primary task",
        "source_sha256": {str(p): sha(p) for p in (SOURCE / "dataset/dataset.jsonl", SOURCE / "dataset/frozen_protocol.json",
                          HERE / "train_downstream.py", HERE / "build_downstream.py")},
        "limitations": ["ELDA and Frequency original component pools have different diversity (103 vs 39 used subcircuits).",
                        "Uses the same held-out test families as the timing study, not a new confirmation population."],
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        old = read(target)
        assert {k: v for k, v in old.items() if k != "created_utc"} == protocol, "Frozen protocol mismatch"
    else:
        write(target, {**protocol, "created_utc": now()})
    return read(target)


def parse(log, expected_cells):
    errors = [s for s in log.splitlines() if re.search(r"\[ERROR|\bError(?:\s|:)|ELDA_LABEL_ERROR", s)]
    if errors:
        raise ValueError(" | ".join(errors[:3]))
    value = lambda key: float(re.search(rf"^{key} (\S+)$", log, re.M)[1])
    assert int(value("ELDA_INSTANCES")) == expected_cells, "Instance count mismatch after link/flatten"
    totals = [line.split() for line in log.splitlines() if line.startswith("Total ")]
    assert len(totals) == 1 and "Power (Watts)" in log
    internal, switching = float(totals[0][1]), float(totals[0][2])
    record = {"internal_hpwl_um": value("ELDA_INTERNAL_HPWL_UM"), "total_hpwl_um": value("ELDA_TOTAL_HPWL_UM"),
              "placed_arrival_ps": 1000 * value("ELDA_PLACED_ARRIVAL_NS"),
              "placed_dynamic_power_uW": 1e6 * (internal + switching)}
    assert all(math.isfinite(v) and v >= 0 for v in record.values())
    return record


def label_one(row, folder=None):
    folder = folder or OUT / "labels" / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "label.json"
    identity = {"netlist_sha256": sha(row["netlist"]), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    if target.exists() and read(target)["input_identity"] == identity:
        return read(target)
    tcl = folder / "place.tcl"
    tcl.write_text(PLACE_TCL.format(platform=PLATFORM, netlist=row["netlist"]))
    started = time.monotonic()
    run = subprocess.run([OPENROAD, "-no_init", "-threads", "1", "-exit", str(tcl)], capture_output=True, text=True,
                         timeout=600, cwd=folder)
    log = run.stdout + run.stderr
    (folder / "place.log").write_text(log)
    assert run.returncode == 0, f"OpenROAD return code {run.returncode}: {row['id']}"
    record = {"id": row["id"], "input_identity": identity, "seconds": time.monotonic() - started,
              **parse(log, len(row["graph"]["cell_types"]))}
    write(target, record)
    return record


def label_all(workers):
    freeze()
    rows = load_jsonl(SOURCE / "dataset/dataset.jsonl")
    status("labeling", planned=len(rows))
    labels, failures = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(label_one, row): row["id"] for row in rows}
        for future in as_completed(futures):
            try:
                labels[futures[future]] = future.result()
            except Exception as exc:  # recorded, never silently dropped
                failures[futures[future]] = repr(exc)
            if (len(labels) + len(failures)) % 200 == 0:
                status("labeling", completed=len(labels), failed=len(failures), planned=len(rows))
    write(OUT / "label_failures.json", failures)
    assert not failures, f"{len(failures)} labeling failures; see label_failures.json"
    with (OUT / "dataset.jsonl").open("w") as handle:
        for row in rows:
            keep = {k: row[k] for k in ("id", "source", "split", "family", "family_sources", "netlist", "recipe", "graph")}
            handle.write(json.dumps({**keep, **{k: labels[row["id"]][k] for k in TASKS}}) + "\n")
    # Determinism QA: re-place six netlists in fresh folders and require identical labels.
    indexed = {r["id"]: r for r in rows}
    checks = []
    for sid in [f"{g}_{i:04d}" for g in ("real_test", "elda_stitch", "frequency_stitch") for i in range(2)]:
        again = label_one(indexed[sid], OUT / "label_quality" / sid)
        checks.append({"id": sid, **{k: [labels[sid][k], again[k]] for k in TASKS},
                       "identical": all(math.isclose(labels[sid][k], again[k], rel_tol=1e-9) for k in TASKS)})
    assert all(c["identical"] for c in checks), "Placement labels not deterministic"
    write(OUT / "label_audit.json", {"planned": len(rows), "successful": len(labels), "failed": 0,
                                     "determinism_checks": checks, "dataset_sha256": sha(OUT / "dataset.jsonl"),
                                     "mean_seconds": sum(r["seconds"] for r in labels.values()) / len(labels)})
    status("labels_complete", completed=len(labels))


def data(task):
    import numpy as np
    from train_downstream import select_unique_extra, tensors_from_rows
    rows = load_jsonl(OUT / "dataset.jsonl")
    # The reused serializer reads its target from "max_arrival_ns"; here it carries the task label.
    items, cells, pins = tensors_from_rows([{**r, "max_arrival_ns": r[task]} for r in rows], load_specs())
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    extra = select_unique_extra(real)
    assert len(real) == 765 and len(val) == 192 and len(test) == 256
    assert not ({r["family"] for r in real} & {r["family"] for r in val + test})
    groups = {g: ([] if g == "real_only" else extra if g == "extra_real" else [r for r in items if r["source"] == g]) for g in GROUPS}
    assert all(len(v) == (0 if g == "real_only" else 256) for g, v in groups.items())
    return cells, pins, real[:64], val, test, groups


def fit_job(task, group, count, seed):
    import numpy as np
    import torch
    from torch import nn
    from train_downstream import Predictor, pack, predict
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    output = OUT / "training" / task / f"R64_{group}_aug{count}_seed{seed}.pt"
    metadata_path = output.with_suffix(".metadata.json")
    if metadata_path.exists():
        return read(metadata_path)
    cells, pins, base, val, _, groups = data(task)
    config = read(OUT / "frozen_protocol.json")["predictor"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.cat([r["numeric"] for r in base])
    g = torch.stack([r["globals"] for r in base])
    scalers = (x.mean(0), x.std(0, unbiased=False).clamp(min=.1), g.mean(0), g.std(0, unbiased=False).clamp(min=.1))
    ymean = float(np.mean([r["y"] for r in base]))
    ystd = max(float(np.std([r["y"] for r in base])), .01)
    model = Predictor(len(cells), len(pins), config["hidden"], config["layers"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    validation_y = np.asarray([r["y"] for r in val])
    best, best_step, best_state = float("inf"), 0, None
    begin = time.monotonic()
    for step in range(1, config["max_steps"] + 1):
        model.train()
        chosen = rng.choices(base, k=16 - count) + (rng.choices(groups[group], k=count) if count else [])
        loss = nn.functional.mse_loss(model(pack(chosen, *scalers)), torch.tensor([(r["y"] - ymean) / ystd for r in chosen]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % config["validation_interval"] == 0 or step == config["max_steps"]:
            mae = float(np.abs(predict(model, val, scalers, ymean, ystd) - validation_y).mean())
            if mae < best:
                best, best_step = mae, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "scalers": scalers, "ymean": ymean, "ystd": ystd, "best_step": best_step,
                "task": task, "augmentation_per_batch": count}, output)
    obj = {"task": task, "group": group, "augmentation_per_batch": count, "augmentation_percent": count * 100 / 16,
           "seed": seed, "validation_MAE": best, "selected_step": best_step, "training_seconds": time.monotonic() - begin,
           "parameter_count": sum(p.numel() for p in model.parameters()), "checkpoint_sha256": sha(output),
           "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    assert obj["parameter_count"] == read(OUT / "frozen_protocol.json")["parameter_count_expected"]
    write(metadata_path, obj)
    return obj


def plan():
    return [(t, g, c, s) for t in TASKS for g in GROUPS for c in ((0,) if g == "real_only" else COUNTS) for s in SEEDS]


def fit_all(workers):
    freeze()
    assert read(OUT / "label_audit.json")["dataset_sha256"] == sha(OUT / "dataset.jsonl")
    jobs = plan()
    status("training", completed=0, planned=len(jobs))
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fit_job, *job) for job in jobs]):
            records.append(future.result())
            status("training", completed=len(records), planned=len(jobs))
    selected = []
    for task in TASKS:
        for group in GROUPS:
            options = []
            for count in ((0,) if group == "real_only" else COUNTS):
                part = [r for r in records if (r["task"], r["group"], r["augmentation_per_batch"]) == (task, group, count)]
                assert len(part) == len(SEEDS)
                options.append({"task": task, "group": group, "augmentation_per_batch": count,
                                "validation_MAE": sum(r["validation_MAE"] for r in part) / len(part)})
            selected.append(min(options, key=lambda r: (r["validation_MAE"], TIES.get(r["augmentation_per_batch"], 0))))
    write(OUT / "validation_selection.json", {"created_utc": now(), "fits": len(records), "selected": selected,
                                              "selection_frozen_before_test_scoring": True,
                                              "protocol_sha256": sha(OUT / "frozen_protocol.json")})
    status("validation_selected", fits=len(records))


def evaluate():
    import numpy as np
    import torch
    from train_downstream import Predictor, metrics, predict
    torch.set_num_threads(2)
    selection = read(OUT / "validation_selection.json")
    config = read(OUT / "frozen_protocol.json")["predictor"]
    per_seed, predictions, summary = [], [], []
    for task in TASKS:
        cells, pins, _, _, test, _ = data(task)
        y = np.asarray([r["y"] for r in test])
        families = [r["family"] for r in test]
        for choice in [s for s in selection["selected"] if s["task"] == task]:
            group, count = choice["group"], choice["augmentation_per_batch"]
            maes, r2s = [], []
            for seed in SEEDS:
                path = OUT / "training" / task / f"R64_{group}_aug{count}_seed{seed}.pt"
                assert sha(path) == read(path.with_suffix(".metadata.json"))["checkpoint_sha256"]
                obj = torch.load(path, map_location="cpu", weights_only=False)
                model = Predictor(len(cells), len(pins), config["hidden"], config["layers"])
                model.load_state_dict(obj["model"])
                values = predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])
                m = metrics(y, values, families)
                maes.append(m["MAE_ns"])
                r2s.append(m["R2"])
                per_seed.append({"task": task, "group": group, "augmentation_percent": count * 100 / 16, "seed": seed,
                                 "MAE": m["MAE_ns"], "R2": m["R2"], "Spearman": m["Spearman"]})
                predictions += [{"task": task, "group": group, "augmentation_percent": count * 100 / 16, "seed": seed,
                                 "id": s["id"], "family": s["family"], "target": s["y"], "prediction": float(v)}
                                for s, v in zip(test, values)]
            summary.append({"task": task, "group": group, "augmentation_percent": count * 100 / 16,
                            "MAE_mean": float(np.mean(maes)), "MAE_seed_SD": float(np.std(maes, ddof=1)),
                            "R2_mean": float(np.mean(r2s)), "R2_seed_SD": float(np.std(r2s, ddof=1)),
                            "seeds_better_than_real_only": None})
    for row in summary:
        ref = next(r for r in summary if r["task"] == row["task"] and r["group"] == "real_only")
        row["MAE_reduction_vs_real_only_percent"] = 100 * (ref["MAE_mean"] - row["MAE_mean"]) / ref["MAE_mean"]
        ours = [r["MAE"] for r in per_seed if (r["task"], r["group"]) == (row["task"], row["group"])]
        theirs = [r["MAE"] for r in per_seed if (r["task"], r["group"]) == (row["task"], "real_only")]
        row["seeds_better_than_real_only"] = sum(a < b for a, b in zip(ours, theirs))
    write_csv(OUT / "per_seed.csv", per_seed)
    write_csv(OUT / "test_predictions.csv", predictions)
    write_csv(OUT / "summary.csv", summary)
    status("complete", summary=str(OUT / "summary.csv"))
    print(json.dumps(summary, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("freeze", "label", "fit", "evaluate", "run"))
    p.add_argument("--label-workers", type=int, default=64)
    p.add_argument("--fit-workers", type=int, default=48)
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
