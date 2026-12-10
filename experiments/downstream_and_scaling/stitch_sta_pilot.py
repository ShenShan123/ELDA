#!/usr/bin/env python3
"""Reuse frozen gate-level modules, stitch a forward chain, independently label STA.

This is a new extended_study data augmentation adapter, not part of ELDA generation.
No synthesis/optimization is performed. Original internal assignments are retained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from audit_frozen import HF, HERE, read, sha, write

LIBERTY = Path("/opt/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib")


def library_cells(path):
    text = path.read_text()
    starts = list(re.finditer(r'\bcell\s*\(\s*([^\s)]+)\s*\)\s*\{', text))
    seq, known = set(), set()
    for i, match in enumerate(starts):
        name = match[1].strip('"')
        body = text[match.end():starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        known.add(name)
        if re.search(r'\b(?:ff|latch|ff_bank|latch_bank)\s*\(', body):
            seq.add(name)
    return known, seq


def read_module(path, known, sequential, read_timeout=0):
    if read_timeout:
        raw = subprocess.run(["cat", "--", str(path)], capture_output=True, check=True, timeout=read_timeout).stdout
    else:
        raw = Path(path).read_bytes()
    text = raw.decode("utf-8")
    # The frozen exporter prepends blackbox cell stubs. Liberty provides real arcs.
    modules = re.findall(r'\bmodule\s+(\w+)\s*\([^;]*\);(.*?)\bendmodule\b', text, re.S)
    if not modules:
        raise ValueError("no_exported_module")
    name, body = modules[-1]
    inputs = re.findall(r'\binput\s+(\w+)\s*;', body)
    outputs = re.findall(r'\boutput\s+(\w+)\s*;', body)
    instances = re.findall(r'^\s*(\w+)\s+\w+\s*\(', body, re.M)
    if not instances:
        raise ValueError("no_cell_instances")
    if set(instances) - known:
        raise ValueError("unknown_liberty_cell")
    if set(instances) & sequential:
        raise ValueError("sequential_cell")
    if not inputs or not outputs:
        raise ValueError("empty_interface")
    return {"name": name, "body": body, "inputs": inputs, "outputs": outputs,
            "instances": len(instances), "path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def pool(source, known, sequential, bridge_width, manifest=None, scan_limit=0, read_timeout=0):
    eligible, records = [], []
    if manifest:
        candidates = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    else:
        ledger = {int(r["attempt"]): r for r in csv.DictReader((HF / "attempts" / source / "attempts.csv").open())}
        candidates = [{"path": str(p / "candidate.verify_only.v"), "report_path": str(p / "report.json"),
                       "attempt": int(p.name.split("_")[-1]), "frozen_yosys_valid": ledger[int(p.name.split("_")[-1])]["yosys_valid"].lower() == "true"}
                      for p in sorted((HF / "attempts" / source / "attempts").glob("attempt_*"))]
    if scan_limit:
        candidates = candidates[:scan_limit]
    for c in candidates:
        row = {**c, "source": source}
        try:
            if manifest and (c.get("split") != "train" or not c.get("family")):
                raise ValueError("real_manifest_requires_train_family")
            if not manifest and not c["frozen_yosys_valid"]:
                raise ValueError("frozen_yosys_failure")
            module = read_module(c["path"], known, sequential, read_timeout)
            if min(len(module["inputs"]), len(module["outputs"])) < bridge_width:
                raise ValueError("insufficient_bridge_ports")
            row.update(eligible=True, reason="", cell_count=module["instances"], sha256=module["sha256"])
            eligible.append({**module, "provenance": c})
        except subprocess.TimeoutExpired:
            row.update(eligible=False, reason="artifact_read_timeout", eligibility_unknown=True)
        except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as e:
            row.update(eligible=False, reason=str(e))
        records.append(row)
    return eligible, records


def stitch(modules, path, bridge_width):
    """Connect stage i outputs to i+1 inputs without fanin inference or cycles."""
    definitions, declarations, instances, top_inputs, top_outputs, seams = [], [], [], [], [], []
    for i, module in enumerate(modules):
        name = f"reused_stage_{i}"
        definitions.append(f"module {name}({', '.join(module['inputs'] + module['outputs'])});\n{module['body']}\nendmodule\n")
        conns = []
        for j, pin in enumerate(module["inputs"]):
            if i and j < bridge_width:
                net = f"s{i-1}_out{j}"
                seams.append({"from_stage": i - 1, "from_pin": modules[i - 1]["outputs"][j], "to_stage": i, "to_pin": pin, "net": net})
            else:
                net = f"s{i}_in{j}"
                top_inputs.append(net)
                declarations.append(f"  input {net};")
            conns.append(f".{pin}({net})")
        for j, pin in enumerate(module["outputs"]):
            net = f"s{i}_out{j}"
            if i < len(modules) - 1 and j < bridge_width:
                declarations.append(f"  wire {net};")
            else:
                top_outputs.append(net)
                declarations.append(f"  output {net};")
            conns.append(f".{pin}({net})")
        instances.append(f"  {name} stage_{i}({', '.join(conns)});")
    top = f"module rebuttal_stitch({', '.join(top_inputs + top_outputs)});\n" + "\n".join(declarations + instances) + "\nendmodule\n"
    path.write_text("\n".join(definitions) + top)
    return {"top": "rebuttal_stitch", "stages": len(modules), "cells": sum(m["instances"] for m in modules),
            "input_count": len(top_inputs), "output_count": len(top_outputs), "seams": seams,
            "components": [{"path": m["path"], "sha256": m["sha256"], **m["provenance"]} for m in modules],
            "netlist_sha256": sha(path)}


def label_sta(netlist, liberty, output, sta_bin="/usr/bin/sta"):
    output.mkdir(parents=True, exist_ok=True)
    script = output / "label.tcl"
    # Source Tcl paths are local absolute paths inside braces; reject brace injection.
    for p in (liberty, netlist):
        if any(ch in str(p) for ch in "{}\n"):
            raise ValueError("unsupported_tcl_path")
    script.write_text(f'''read_liberty {{{liberty.resolve()}}}
read_verilog {{{netlist.resolve()}}}
link_design rebuttal_stitch
create_clock -name virtual_io -period 100.0
set_input_delay 0.0 -clock virtual_io [all_inputs]
set_output_delay 0.0 -clock virtual_io [all_outputs]
set_input_transition 0.02 [all_inputs]
set_load 5.0 [all_outputs]
report_units
check_setup -verbose
set paths [find_timing_paths -from [all_inputs] -to [all_outputs] -path_delay max]
if {{[llength $paths] == 0}} {{ puts "ELDA_LABEL_ERROR no_pi_po_path"; exit 2 }}
set path [lindex $paths 0]
puts "ELDA_MAX_ARRIVAL [expr 100.0 - [get_property $path slack]]"
report_checks -from [all_inputs] -to [all_outputs] -path_delay max -digits 8
exit
''')
    start = time.perf_counter()
    try:
        run = subprocess.run([sta_bin, "-exit", str(script)], text=True, capture_output=True, timeout=60)
        log = run.stdout + run.stderr
        elapsed = time.perf_counter() - start
        (output / "sta.log").write_text(log)
        # Parse the 8-decimal direct arrival, avoiding subtraction of a rounded
        # slack near 100 ns (the property printer defaults to fewer digits).
        arrivals = re.findall(r"(?m)^\s*([+\deE.]+)\s+data arrival time\s*$", log)
        errors = re.findall(r"(?im)^.*(?:\berror\b|\bnot found\b|\bnot linked\b|\bcombinational loop\b).*$", log)
        units_ok = bool(re.search(r"time\s+1ns", log) and re.search(r"capacitance\s+1fF", log))
        success = run.returncode == 0 and bool(arrivals) and not errors and units_ok
        arrival = max(map(float, arrivals)) if arrivals else None
        success = success and arrival is not None and math.isfinite(arrival) and arrival > 0
        return {"status": "ok" if success else "sta_failure", "max_arrival_ns": arrival,
                "seconds": elapsed, "returncode": run.returncode, "errors": errors, "units_verified": units_ok,
                "critical_path_stages": len(set(re.findall(r"stage_(\d+)/", log)))}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "max_arrival_ns": None, "seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["ELDA", "FrequencySampler", "Real"], required=True)
    parser.add_argument("--real-manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--liberty", type=Path, default=LIBERTY)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--bridge-width", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--scan-limit", type=int, default=0, help="Engineering pilot only; 0 scans all frozen attempts")
    parser.add_argument("--read-timeout", type=float, default=1.0, help="Per-artifact read timeout; timeouts stay visible in pool manifest")
    args = parser.parse_args()
    if args.source == "Real" and not args.real_manifest:
        parser.error("Real requires --real-manifest with train split and family")
    if min(args.samples, args.stages, args.bridge_width) < 1:
        parser.error("samples, stages, bridge-width must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    known, sequential = library_cells(args.liberty)
    eligible, records = pool(args.source, known, sequential, args.bridge_width, args.real_manifest, args.scan_limit, args.read_timeout)
    with (args.out / "pool_manifest.jsonl").open("w") as f:
        for row in records:
            f.write(json.dumps(row) + "\n")
    summary = {"source": args.source, "raw_pool_n": len(records), "eligible_pool_n": len(eligible),
               "reasons": dict(Counter(r["reason"] for r in records if not r["eligible"])),
               "liberty": str(args.liberty), "liberty_sha256": sha(args.liberty),
               "sta_version": subprocess.run(["/usr/bin/sta", "-version"], capture_output=True, text=True).stdout.strip(),
               "seed": args.seed, "stages": args.stages, "bridge_width": args.bridge_width, "read_timeout": args.read_timeout,
               "conditions": {"PVT": "Nangate45 typical, library nominal values", "input_arrival_ns": 0,
                              "input_slew_ns": 0.02, "output_load_pf": 0.005,
                              "clock": "100ns virtual I/O reference", "parasitics": "none; cell/pin capacitance only", "optimization": "none"}}
    write(args.out / "pool_summary.json", summary)
    if len(eligible) < args.stages or math.perm(len(eligible), args.stages) < args.samples:
        raise SystemExit("Not enough eligible components")
    rng, used, results = random.Random(args.seed), set(), []
    for index in range(args.samples):
        # Unique ordered recipes; no label-dependent selection or replacement.
        while True:
            selection = tuple(rng.sample(range(len(eligible)), args.stages))
            if selection not in used:
                used.add(selection)
                break
        folder = args.out / f"assembly_{index:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        recipe = stitch([eligible[i] for i in selection], folder / "design.v", args.bridge_width)
        write(folder / "recipe.json", recipe)
        result = {"source": args.source, "sample": index, **label_sta(folder / "design.v", args.liberty, folder),
                  "cells": recipe["cells"], "recipe": str(folder / "recipe.json"), "netlist_sha256": recipe["netlist_sha256"]}
        results.append(result)
        write(folder / "label.json", result)
        print(json.dumps(result), flush=True)
    write(args.out / "pilot_results.json", {"summary": summary, "results": results})


if __name__ == "__main__":
    main()
