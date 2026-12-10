"""Independent Boolean simulation labels on the existing frozen circuit corpus."""
from __future__ import annotations

import datetime
import hashlib
import json
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl, load_specs

ORIGINAL = HERE / "run_20261025"
OUT = HERE / "run_20261027_activity"
LIBERTY = Path("/opt/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib")
YOSYS = Path("/opt/OpenROAD/oss-cad-suite/bin/yosys")
IVERILOG = Path("/opt/OpenROAD/oss-cad-suite/bin/iverilog")
VVP = Path("/opt/OpenROAD/oss-cad-suite/bin/vvp")
PATTERNS = 4096


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status(stage, **extra):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **extra})


def make_library():
    OUT.mkdir(exist_ok=True)
    path = OUT / "nangate45_behavioral.v"
    command = f"read_liberty -ignore_miss_func {LIBERTY}; write_verilog -noattr {path}"
    run = subprocess.run([str(YOSYS), "-Q", "-T", "-p", command], capture_output=True, text=True, timeout=60)
    (OUT / "library_generation.log").write_text(run.stdout + run.stderr)
    assert run.returncode == 0
    return path


def interface(path):
    modules = re.findall(r"\bmodule\s+(\w+)\s*\([^;]*\);(.*?)\bendmodule\b", Path(path).read_text(), re.S)
    assert modules
    name, body = modules[-1]
    inputs = re.findall(r"\binput\s+(\w+)\s*;", body)
    outputs = re.findall(r"\boutput\s+(\w+)\s*;", body)
    assert inputs and outputs and len(set(inputs + outputs)) == len(inputs + outputs)
    return name, inputs, outputs


def count_responses(lines, width):
    tokens = [s.strip() for s in lines]
    assert len(tokens) >= 2 and width > 0
    assert all(re.fullmatch(r"[0-9a-fA-F]+", s) for s in tokens), "Non-binary, X/Z or malformed simulation output"
    values = [int(s, 16) for s in tokens]
    assert max(values) < 1 << width
    transitions = sum((a ^ b).bit_count() for a, b in zip(values, values[1:]))
    ever_one, always_one = 0, (1 << width) - 1
    for value in values:
        ever_one |= value
        always_one &= value
    denominator = (len(values) - 1) * width
    return {"patterns": len(values), "outputs": width, "transitions": transitions, "denominator": denominator,
            "toggle_fraction": transitions / denominator,
            "observed_active_output_fraction": (ever_one ^ always_one).bit_count() / width,
            "mean_output_one_fraction": sum(v.bit_count() for v in values) / (len(values) * width)}


def simulate(path, folder, patterns=None, seed=20261028):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    top, inputs, outputs = interface(path)
    if patterns is None:
        rng = random.Random(seed)
        patterns = [rng.getrandbits(len(inputs)) for _ in range(PATTERNS)]
    assert all(0 <= v < 1 << len(inputs) for v in patterns)
    pattern_path, response_path = folder / "patterns.hex", folder / "responses.hex"
    pattern_path.write_text("".join(f"{value:0{(len(inputs) + 3) // 4}x}\n" for value in patterns))
    connections = [f".{pin}(stimulus[{i}])" for i, pin in enumerate(inputs)]
    connections += [f".{pin}(response[{i}])" for i, pin in enumerate(outputs)]
    bench = f'''`timescale 1ns/1ps
module tb;
  reg [{len(inputs)-1}:0] stimulus;
  wire [{len(outputs)-1}:0] response;
  reg [{len(inputs)-1}:0] patterns[0:{len(patterns)-1}];
  integer i; integer fd;
  {top} dut({', '.join(connections)});
  initial begin
    $readmemh("{pattern_path}", patterns);
    fd=$fopen("{response_path}", "w");
    if (fd == 0) $fatal(1,"Cannot open response file");
    for(i=0;i<{len(patterns)};i=i+1) begin
      stimulus=patterns[i]; #1;
      if ((^response)===1'bx) $fatal(1,"Unknown output after settling");
      $fdisplay(fd,"%h",response);
    end
    $fclose(fd); $finish;
  end
endmodule
'''
    bench_path = folder / "tb.sv"
    bench_path.write_text(bench)
    executable = folder / "simulation.vvp"
    start = time.monotonic()
    compile_run = subprocess.run([str(IVERILOG), "-g2012", "-s", "tb", "-o", str(executable),
                                  str(OUT / "nangate45_behavioral.v"), str(path), str(bench_path)],
                                 capture_output=True, text=True, timeout=60)
    (folder / "compile.log").write_text(compile_run.stdout + compile_run.stderr)
    assert compile_run.returncode == 0, f"Icarus compile failure: {path}"
    sim = subprocess.run([str(VVP), str(executable)], capture_output=True, text=True, timeout=60)
    (folder / "simulation.log").write_text(sim.stdout + sim.stderr)
    assert sim.returncode == 0, f"Simulation failure: {path}: {sim.stdout}"
    lines = response_path.read_text().splitlines()
    assert len(lines) == len(patterns)
    result = {**count_responses(lines, len(outputs)), "inputs": len(inputs), "seed": seed,
              "seconds": time.monotonic() - start, "response_sha256": sha(response_path),
              "pattern_sha256": sha(pattern_path), "netlist_sha256": sha(path),
              "unit": "fraction", "simulation": "zero-delay settled Boolean outputs"}
    write(folder / "label.json", result)
    return result


def quality():
    make_library()
    root = OUT / "semantic_checks"
    root.mkdir(exist_ok=True)
    cases = {
        "buffer": ("module probe(a,y); input a; output y; BUF_X1 u(.A(a),.Z(y)); endmodule", [0, 0, 1, 1, 0], [0, 0, 1, 1, 0]),
        "inverter": ("module probe(a,y); input a; output y; INV_X1 u(.A(a),.ZN(y)); endmodule", [0, 0, 1, 1, 0], [1, 1, 0, 0, 1]),
        "and": ("module probe(a,b,y); input a; input b; output y; AND2_X1 u(.A1(a),.A2(b),.ZN(y)); endmodule", [0, 1, 2, 3, 0], [0, 0, 0, 1, 0]),
        "nand": ("module probe(a,b,y); input a; input b; output y; NAND2_X1 u(.A1(a),.A2(b),.ZN(y)); endmodule", [0, 1, 2, 3, 0], [1, 1, 1, 0, 1]),
        "reconvergent_xor": ("module probe(a,y); input a; output y; XOR2_X1 u(.A(a),.B(a),.Z(y)); endmodule", [0, 1, 1, 0, 1], [0, 0, 0, 0, 0]),
        "constant": ("module probe(a,y); input a; output y; BUF_X1 u(.A(1'b0),.Z(y)); endmodule", [0, 1, 0, 1, 0], [0, 0, 0, 0, 0]),
        "shared_output": ("module probe(a,tap,y); input a; output tap; output y; BUF_X1 u(.A(a),.Z(tap)); INV_X1 v(.A(tap),.ZN(y)); endmodule", [0, 0, 1, 1, 0], [2, 2, 1, 1, 2]),
        "half_adder": ("module probe(a,b,carry,sum); input a; input b; output carry; output sum; HA_X1 u(.A(a),.B(b),.CO(carry),.S(sum)); endmodule", [0, 1, 2, 3, 0], [0, 2, 2, 1, 0]),
    }
    records = []
    for name, (verilog, patterns, expected) in cases.items():
        directory = root / name
        directory.mkdir(exist_ok=True)
        path = directory / "probe.v"
        path.write_text(verilog + "\n")
        result = simulate(path, directory, patterns)
        actual = [int(s, 16) for s in (directory / "responses.hex").read_text().splitlines()]
        assert actual == expected, (name, actual, expected)
        assert result["transitions"] == sum((a ^ b).bit_count() for a, b in zip(expected, expected[1:]))
        records.append({"case": name, "passed": True, "toggle_fraction": result["toggle_fraction"]})
    write(root / "summary.json", {"passed": len(records), "tested": len(records), "cases": records,
          "counting": "Python integer XOR/bit_count from saved output snapshots, no simulator popcount expression.",
          "pilot_note": "An initial /tmp feasibility bench using Icarus $countones(expression) showed incorrect width-extension counts. It is not used for formal labels; saved hex snapshots and exact Python counting replace it."})
    return records


def freeze():
    assert read(OUT / "semantic_checks/summary.json")["passed"] == 8
    config = read(ORIGINAL / "dataset/frozen_protocol.json")["predictor"]
    config = {**config, "real_budgets": [64]}
    protocol = {
        "name": "Frozen-circuit output switching-activity prediction", "client_date": "2026-10-27",
        "prior_results": "Timing and both power studies were observed; no activity-predictor outcomes observed before this freeze.",
        "generator_policy": "No generator training/sampling, no new netlists; reuse all 1981 original circuits and their static graph features.",
        "label": {"method": "Icarus Verilog simulation using Yosys Liberty-derived behavioral models", "patterns": PATTERNS,
                  "inputs": "IID Bernoulli(0.5) per input and vector", "seed": "first16hex(SHA256('activity-v1:20261028:' + sample_id))",
                  "settling": "1ns between vectors, zero-delay gate models; no glitches or SDF", "target": "mean PO transition fraction across consecutive vectors",
                  "formula": "sum popcount(output[t] XOR output[t-1]) / ((T-1)*number_of_outputs)", "unit": "fraction",
                  "reported_MAE": "fraction and percentage points (fraction*100)",
                  "eligibility": "Require every original circuit to compile and produce only fully defined binary outputs; no model-outcome-based exclusions. Abort and report any failure.",
                  "scope": "Logical behavior under random stimuli; not a prescribed target function, proof of functional equivalence or physical switching power."},
        "predictor": config, "real_budget": 64, "augmentation_count": 256, "parameter_count_expected": 81521,
        "groups": ["real_only", "real_stitch", "frequency_stitch", "elda_stitch", "extra_real"],
        "augmentation_per_batch_grid": [4, 8, 12], "predictor_seeds": [0, 1, 2],
        "GNN_fits": 33, "GNN_parity": "500-step 50% adapter comparison against original unit-agnostic fit_gnn before main fits",
        "selection": "One ratio per source/model using mean real-validation MAE across all 3 GNN seeds; ties prefer 50%,25%,75%. Real-only and extra-real remain fixed controls.",
        "baselines": ["SimpleRidge", "CellCountRidge"], "ridge_alpha": 1,
        "test_policy": "Complete all 33 GNNs and all validation selections before any test scoring; retain the entire grid irrespective of outcomes.",
        "bootstrap": {"replicates": 5000, "seed": 20261029, "unit": "test family", "delta": "ELDA minus control",
                      "scope": "Exploratory, conditional on fixed pools/seeds/validation selection. No multiple comparison or adaptive task-selection correction."},
        "limitations": ["One library, bounded circuits, original 27 held-out test families reused across tasks.",
                        "ELDA/Frequency available subcircuit diversity differs; not a capacity-matched generator comparison."],
        "source_sha256": {str(p): sha(p) for p in (ORIGINAL / "dataset/dataset.jsonl", ORIGINAL / "dataset/frozen_protocol.json",
                          HERE / "train_downstream.py", HERE / "power_mix_search.py", Path(__file__), HERE / "activity_prediction.py", LIBERTY, YOSYS, IVERILOG, VVP)},
        "behavioral_library_sha256": sha(OUT / "nangate45_behavioral.v"),
    }
    path = OUT / "frozen_protocol.json"
    if path.exists():
        assert {k: v for k, v in read(path).items() if k != "created_utc"} == protocol
    else:
        write(path, {**protocol, "created_utc": now()})
    return read(path)


def label_one(row):
    folder = OUT / "labels" / row["id"]
    identity = {"netlist_sha256": sha(row["netlist"]), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    if (folder / "label.json").exists():
        record = read(folder / "label.json")
        if "identity" in record:
            assert record["identity"] == identity
            return record
    seed = int(hashlib.sha256(("activity-v1:20261028:" + row["id"]).encode()).hexdigest()[:16], 16)
    result = simulate(Path(row["netlist"]), folder, seed=seed)
    assert result["inputs"] == row["graph"]["globals"][2] and result["outputs"] == row["graph"]["globals"][3]
    result.update(id=row["id"], identity=identity)
    write(folder / "label.json", result)
    return result


def label_all(workers=8):
    freeze()
    rows = load_jsonl(ORIGINAL / "dataset/dataset.jsonl")
    status("labeling", planned=len(rows), completed=0)
    labels = {}
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(label_one, row) for row in rows]
        for future in as_completed(futures):
            r = future.result()
            labels[r["id"]] = r
            if len(labels) % 128 == 0:
                status("labeling", planned=len(rows), completed=len(labels))
                print({"activity_labels": len(labels), "planned": len(rows)}, flush=True)
    with (OUT / "dataset.jsonl").open("w") as handle:
        for row in rows:
            fields = ("id", "source", "split", "family", "family_sources", "netlist", "recipe", "graph")
            handle.write(json.dumps({**{k: row[k] for k in fields}, **labels[row["id"]]}) + "\n")
    write(OUT / "label_audit.json", {"planned": len(rows), "successful": len(labels), "failures": 0,
          "seconds": time.monotonic() - start, "unit": "fraction", "dataset_sha256": sha(OUT / "dataset.jsonl"),
          "semantic_checks_passed": 8, "patterns_per_circuit": PATTERNS, "full_input_output_sequences_retained": True})
    status("labels_complete", completed=len(rows))


def data():
    import numpy as np
    from train_downstream import select_unique_extra, tensors_from_rows
    rows = load_jsonl(OUT / "dataset.jsonl")
    adapted = [{**r, "max_arrival_ns": r["toggle_fraction"]} for r in rows]
    items, cells, pins = tensors_from_rows(adapted, load_specs())
    indexed = {r["id"]: r for r in rows}
    for item in items:
        item["cell_counts"] = np.asarray([indexed[item["id"]]["graph"]["histogram"].get(c, 0) for c in cells], dtype=float)
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    assert len(real) == 765 and len(val) == 192 and len(test) == 256
    assert len({r["family"] for r in test}) == 27
    assert not ({r["family"] for r in real} & {r["family"] for r in val + test})
    groups = {g: ([] if g == "real_only" else select_unique_extra(real) if g == "extra_real" else [r for r in items if r["source"] == g])
              for g in ("real_only", "real_stitch", "frequency_stitch", "elda_stitch", "extra_real")}
    assert all(len(v) == (0 if g == "real_only" else 256) for g, v in groups.items())
    return rows, items, cells, pins, real[:64], val, test, groups
