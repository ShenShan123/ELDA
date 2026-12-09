"""Sequential-circuit downstream study (reduced scope: clocked timing, wirelength, power).

Real partitions WITH registers are exported through the same frozen schema and strict
exporter as the combinational study (same splits, family round-robin, duplicate guards).
Generated circuits are the frozen ELDA / Frequency-Sampler attempts that contain registers.
Fixed eligibility rule (set before any label or outcome): every register clock pin must be
driven directly by a primary input; partitions with internally driven clocks are excluded.
Labels come from the placement study's OpenROAD flow with each clock port constrained.
Predictor, mixing grid, selection rule and seeds follow the unstitched study at 64 real
circuits. No generator calls.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import placement_downstream as pd
from audit_frozen import HF, REPO, WORK, read, sha, write, write_csv
from build_downstream import graph_signature, load_jsonl, load_specs
from stitch_sta_pilot import LIBERTY, library_cells

OUT = HERE = None  # set below
from audit_frozen import HERE as _HERE
HERE = _HERE
OUT = HERE / "run_20261102_sequential"
DATA = WORK / "data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD"
AUDIT = REPO / "paper/results/source_net_v61/phase4g_source_clean_manifest/strict_no_cross_duplicate_splits/v61_object_sequence_cross_split_audit.json"
COUNTS_PER_SPLIT = {"train": 768, "val": 192, "test": 256}
POOLS = {"elda_single": "ELDA", "frequency_single": "FrequencySampler"}
GROUPS = ("real_only", "frequency_single", "elda_single", "extra_real")
TASKS = ("min_period_ps", "internal_hpwl_um", "dynamic_power_uW")
SEEDS, COUNTS, TIES = (0, 1, 2), (4, 8, 12), {8: 0, 4: 1, 12: 2, 0: 0}
PERIOD_NS = 100.0
PERIOD_RESOLUTION_NS = 1e-6  # 0.001 ps; bracket width, not label rounding
SLACK_TOLERANCE_NS = 1e-7


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status(stage, **extra):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **extra})


def clock_pins():
    text = LIBERTY.read_text()
    _, seq = library_cells(LIBERTY)
    starts = list(re.finditer(r'\bcell\s*\(\s*([^\s)]+)\s*\)\s*\{', text))
    out = {}
    for i, m in enumerate(starts):
        name = m[1].strip('"')
        if name not in seq:
            continue
        body = text[m.end():starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        out[name] = [pm[1] for pm in re.finditer(r'\bpin\s*\(\s*"?(\w+)"?\s*\)\s*\{', body)
                     if re.search(r'clock\s*:\s*true', body[pm.end():pm.end() + 600])]
    return out


CLOCK_PINS = clock_pins()


def freeze():
    OUT.mkdir(exist_ok=True)
    protocol = {
        "name": "ELDA sequential-circuit downstream study (reduced scope)", "client_date": "2026-11-02", "exploratory": True,
        "prior_observation": "Combinational downstream outcomes observed; no sequential labels or outcomes observed at freeze.",
        "eligibility": "At least one register; every register clock pin (Liberty clock:true) driven directly by a primary input; strict export; >=1 input and output.",
        "real_counts": COUNTS_PER_SPLIT, "pools": POOLS,
        "flow": read(HERE / "run_20261030_placement/frozen_protocol.json")["flow"],
        "timing": "Common ideal clock on all eligible clock ports, 50% duty; other inputs and outputs have 0 ns delay. "
                  "Clock-as-data paths are false. Minimum setup-feasible period is found by bisection of actual OpenSTA "
                  "worst setup slack, including port paths and latch time borrowing; no period-minus-slack formula. "
                  "This is a common-clock, placement-level setup label, not signoff Fmax or hold closure.",
        "timing_search": {"initial_upper_ns": PERIOD_NS, "independent_upper_ns": 137.0,
                          "resolution_ns": PERIOD_RESOLUTION_NS, "slack_tolerance_ns": SLACK_TOLERANCE_NS,
                          "max_repeat_difference_ps": 0.01, "power_clock_restored_ns": PERIOD_NS},
        "power": "internal+switching, input activity 0.1 duty 0.5, clocks per definition, placement-estimated parasitics",
        "tasks": list(TASKS), "predictor": read(HERE / "run_20261030_unstitched/frozen_protocol.json")["predictor"],
        "real_budget": 64, "groups": list(GROUPS), "augmentation_per_batch_grid": list(COUNTS), "seeds": list(SEEDS),
        "selection": "Per task and group, augmentation ratio with lowest mean real-validation MAE over seeds, before test scoring.",
        "revision": ("Revision 2 (2026-11-02, after revision-1 outcomes): revision 1 excluded clock-as-data paths and "
                     "dropped pin arrivals, but period-minus-slack still produced 50,000/100,000 ps labels for 15 "
                     "latch-containing circuits. OpenSTA report_clock_min_period also excludes latch paths, so it is "
                     "not used as a replacement. Search the actual setup-feasibility boundary for every circuit, "
                     "repeat from an independent upper bound, and restore the 100 ns clock before power reporting. "
                     "Preserve revision 1 labels/results/timing models in revision1; all timing fits are new. "
                     "Wirelength and power models are reused only after exact label/feature equality checks."),
        "parent_protocol_sha256": sha(OUT / "revision1/frozen_protocol.json"),
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == protocol, "Frozen protocol mismatch"
    else:
        write(target, {**protocol, "created_utc": now()})


# ----------------------------------------------------------------------------------------
# Netlist parsing, eligibility and graph features (register-aware)
# ----------------------------------------------------------------------------------------
def parse_module(text, specs):
    name, body = re.findall(r'\bmodule\s+(\w+)\s*\([^;]*\);(.*?)\bendmodule\b', text, re.S)[-1]
    inputs = re.findall(r'\binput\s+(\w+)\s*;', body)
    outputs = re.findall(r'\boutput\s+(\w+)\s*;', body)
    cells = []
    for ctype, inst, content in re.findall(r'^\s*(\w+)\s+(\w+)\s*\((.*?)\)\s*;', body, re.M | re.S):
        if ctype in ("input", "output", "wire", "assign"):
            continue
        if ctype not in specs:
            raise ValueError("unknown_cell")
        conns = {pin: net.strip() for pin, net in re.findall(r'\.(\w+)\s*\(\s*([^()]*)\s*\)', content) if net.strip()}
        cells.append((ctype, inst, conns))
    if not cells or not inputs or not outputs:
        raise ValueError("empty_interface")
    return name, body, inputs, outputs, cells


def eligibility(inputs, cells):
    seq = [(t, c) for t, _, c in cells if t in CLOCK_PINS]
    if not seq:
        raise ValueError("no_register")
    clocks = set()
    for ctype, conns in seq:
        for pin in CLOCK_PINS[ctype]:
            net = conns.get(pin)
            if net is None or net not in inputs:
                raise ValueError("internally_driven_clock")
            clocks.add(net)
    return sorted(clocks)


def graph_features(inputs, outputs, cells, specs):
    """Same feature layout as build_downstream.stitch_graph; depth counts combinational
    edges only (edges leaving a register are cut), so register feedback is allowed."""
    types = [t for t, _, _ in cells]
    drivers, loads = {}, defaultdict(list)
    for i, (t, _, conns) in enumerate(cells):
        for pin in specs[t]["outputs"]:
            if pin in conns:
                if conns[pin] in drivers:
                    raise ValueError("multiple_drivers")
                drivers[conns[pin]] = (i, pin)
        for pin in specs[t]["inputs"]:
            if pin not in conns:
                raise ValueError("unassigned_input")
            loads[conns[pin]].append((i, pin))
    features = [[0.] * 8 for _ in cells]
    for i, t in enumerate(types):
        features[i][0], features[i][1] = len(specs[t]["inputs"]), len(specs[t]["outputs"])
    edges = []
    for net, targets in loads.items():
        for v, pin in targets:
            if net in drivers:
                u, outpin = drivers[net]
                edges.append([u, v, outpin, pin])
                features[u][4] += 1
            elif net in inputs:
                features[v][2] += 1
            elif net in ("1'b0", "1'b1"):
                features[v][3] += 1
            else:
                raise ValueError("undriven_input")
    for net in outputs:
        if net in drivers:
            features[drivers[net][0]][5] += 1
    comb = [(u, v) for u, v, _, _ in edges if types[u] not in CLOCK_PINS]
    indeg, children, depth = [0] * len(cells), defaultdict(list), [1] * len(cells)
    for u, v in comb:
        indeg[v] += 1
        children[u].append(v)
    queue = deque(i for i, n in enumerate(indeg) if not n)
    seen = 0
    while queue:
        u = queue.popleft()
        seen += 1
        for v in children[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indeg[v] -= 1
            if not indeg[v]:
                queue.append(v)
    if seen != len(cells):
        raise ValueError("combinational_cycle")
    for i, d in enumerate(depth):
        features[i][6] = d
        features[i][7] = sum(v == i for _, v, _, _ in edges)
    undirected = defaultdict(set)
    for u, v, _, _ in edges:
        undirected[u].add(v)
        undirected[v].add(u)
    visited, largest = set(), 0
    for i in range(len(cells)):
        if i in visited:
            continue
        stack, count = [i], 0
        visited.add(i)
        while stack:
            u = stack.pop()
            count += 1
            for v in undirected[u] - visited:
                visited.add(v)
                stack.append(v)
        largest = max(largest, count)
    graph = {"cell_types": types, "node_features": features, "edges": edges,
             "globals": [len(cells), len(edges), len(inputs), len(outputs), max(depth), sum(depth) / len(depth),
                         max((f[4] for f in features), default=0), largest / len(cells)],
             "histogram": dict(Counter(types))}
    graph["structure_fingerprint"] = graph_signature(types, features, edges)
    return graph


def write_wrapped(body, inputs, outputs, destination):
    """Same single-stage wrapper as the combinational studies (top 'rebuttal_stitch')."""
    ports = inputs + outputs
    stage = f"module reused_stage_0({', '.join(ports)});\n{body}\nendmodule\n"
    decl = [f"  input {p};" for p in inputs] + [f"  output {p};" for p in outputs]
    top = (f"module rebuttal_stitch({', '.join(ports)});\n" + "\n".join(decl) +
           f"\n  reused_stage_0 stage_0({', '.join(f'.{p}({p})' for p in ports)});\nendmodule\n")
    destination.write_text(stage + top)


def make_row(rid, source, split, family, text, specs, folder):
    _, body, inputs, outputs, cells = parse_module(text, specs)
    clocks = eligibility(inputs, cells)
    graph = graph_features(inputs, outputs, cells, specs)
    folder.mkdir(parents=True, exist_ok=True)
    write_wrapped(body, inputs, outputs, folder / "design.v")
    return {"id": rid, "source": source, "split": split, "family": family, "family_sources": [family] if family else [],
            "netlist": str((folder / "design.v").resolve()), "clock_ports": clocks, "graph": graph,
            "registers": sum(t in CLOCK_PINS for t in graph["cell_types"])}


# ----------------------------------------------------------------------------------------
# Dataset construction
# ----------------------------------------------------------------------------------------
def build_real(split, specs):
    sys.path[:0] = [str(REPO), str(REPO / "tools")]
    import torch
    from elda.datamodules.data.circuit_source_net_tokenizer import CircuitSourceNetTokenizer
    from elda.datamodules.data.circuit_pin_slot_tokenizer import PinSlotSpec
    from tools.export_assembled_graph_netlist import load_mapping, parse_liberty_pin_specs
    from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict
    duplicates = set()
    for group in read(AUDIT)["cross_split_groups"]:
        by_split = group["paths_by_split"]
        if split == "test" and (by_split.get("train") or by_split.get("val")):
            duplicates.update(by_split.get("test", []))
        if split == "val" and by_split.get("train"):
            duplicates.update(by_split.get("val", []))
    inv = {r["Design ID"]: r for r in csv.DictReader((HF / "manifests/design_inventory.csv").open())}
    paths = [Path(s) for s in (DATA / f"{split}_source_clean.txt").read_text().splitlines() if s and s not in duplicates]
    rng = random.Random(20261102)
    grouped = {}
    for path in paths:
        design = path.stem.rsplit("__p", 1)[0]
        if design in inv and inv[design]["Split"] == split:
            grouped.setdefault(inv[design]["Base family"], []).append(path)
    for items in grouped.values():
        rng.shuffle(items)
    order = list(grouped)
    rng.shuffle(order)
    ordered = []
    while grouped:
        for family in order:
            if family in grouped:
                ordered.append(grouped[family].pop())
                if not grouped[family]:
                    del grouped[family]
    labels = load_mapping(DATA / "mapping_v61.txt")
    liberty = parse_liberty_pin_specs(LIBERTY)
    pins = {k: PinSlotSpec(inputs=v["inputs"], outputs=v["outputs"], min_required_outputs=1 if v["outputs"] else 0)
            for k, v in liberty.items()}
    meta = torch.load(DATA / "meta.pt", map_location="cpu", weights_only=False)
    tok = CircuitSourceNetTokenizer(max_length=24576, net_id=139, boundary_stub_id=140, label_to_cell=labels, pin_specs=pins)
    tok.set_num_nodes(int(meta["max_num_nodes"]))
    tok.set_pin_name_vocab(list(meta["pin_name_vocab"]))
    tok.set_num_node_and_edge_types(len(meta["cell_type_vocab"]), 0)
    rows, attempts, per_family = [], Counter(), Counter()
    for path in ordered:
        if len(rows) >= COUNTS_PER_SPLIT[split]:
            break
        design = path.stem.rsplit("__p", 1)[0]
        family = inv[design]["Base family"]
        if per_family[family] >= 16:
            continue
        try:
            raw = subprocess.run(["cat", "--", str(path)], capture_output=True, check=True, timeout=5).stdout
            graph = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
            names = {labels.get(int(i), "") for i in graph.x.reshape(-1).tolist() if int(i) not in (139, 140)}
            if not names & set(CLOCK_PINS):
                raise ValueError("no_register")
            decoded = tok.decode(tok(graph))
            records, drivers, loads, summary, multi = build_strict_records(
                decoded, net_id=139, boundary_stub_id=140, label_to_cell=labels, liberty=liberty, multidriver_policy="error")
            if multi or any(summary.get(k, 0) for k in ("strict_missing_required_input_pins", "strict_missing_min_output_count", "deterministic_split_count")):
                raise ValueError("strict_export_failure")
            tmp = OUT / "real_export" / f"{split}_{len(rows):05d}.v"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            emit_strict(records, drivers, loads, output_path=tmp, module_name="real_partition", liberty=liberty, multidriver_policy="error")
            row = make_row(f"real_{split}_{len(rows):04d}", "real", split, family, tmp.read_text(), specs,
                           OUT / "netlists" / f"real_{split}_{len(rows):04d}")
            row["source_graph"] = str(path)
            rows.append(row)
            per_family[family] += 1
            attempts["ok"] += 1
        except subprocess.TimeoutExpired:
            attempts["read_timeout"] += 1
        except (ValueError, KeyError, IndexError, FileNotFoundError, subprocess.CalledProcessError) as e:
            attempts[str(e)[:40]] += 1
    return rows, dict(attempts)


def build_generated(specs):
    rows, attempts = [], Counter()
    for group, name in POOLS.items():
        for entry in load_jsonl(HERE / f"pilot_fullpool_v3/{name}/pool_manifest.jsonl"):
            if entry.get("frozen_yosys_valid") is False:
                attempts[f"{group}:frozen_yosys_failure"] += 1
                continue
            rid = f"{group}_{int(entry['attempt']):04d}"
            try:
                row = make_row(rid, group, "augmentation", None, Path(entry["path"]).read_text(), specs, OUT / "netlists" / rid)
                rows.append(row)
                attempts[f"{group}:ok"] += 1
            except (ValueError, KeyError, IndexError) as e:
                attempts[f"{group}:{str(e)[:30]}"] += 1
    return rows, dict(attempts)


def build():
    freeze()
    specs = load_specs()
    real, audit = [], {}
    for split in ("train", "val", "test"):
        rows, attempts = build_real(split, specs)
        audit[split] = {"rows": len(rows), "attempts": attempts}
        real += rows
    assert not ({r["family"] for r in real if r["split"] == "train"} & {r["family"] for r in real if r["split"] != "train"})
    held = {r["graph"]["structure_fingerprint"] for r in real if r["split"] in ("val", "test")}
    gen, gen_attempts = build_generated(specs)
    rejected = [r["id"] for r in gen if r["graph"]["structure_fingerprint"] in held]
    gen = [r for r in gen if r["id"] not in set(rejected)]
    audit["generated"] = {"attempts": gen_attempts, "heldout_fingerprint_rejected": rejected,
                          "counts": dict(Counter(r["source"] for r in gen))}
    with (OUT / "rows.jsonl").open("w") as handle:
        for r in real + gen:
            handle.write(json.dumps(r) + "\n")
    write(OUT / "construction_audit.json", audit)
    status("built", **{k: v["rows"] for k, v in audit.items() if k != "generated"}, generated=audit["generated"]["counts"])
    print(json.dumps(audit, indent=1)[:3000], flush=True)


# ----------------------------------------------------------------------------------------
# Labels: placement flow + clocked timing + per-cell arrival + power
# ----------------------------------------------------------------------------------------
LABEL_TCL = """{flow}
source {platform}/setRC.tcl
set_wire_rc -signal -layer metal3
estimate_parasitics -placement
create_clock -name clk -period {period} [get_ports {{{clocks}}}]
set data_inputs {{}}
foreach p [all_inputs] {{ if {{[lsearch -exact {{{clocks}}} [get_full_name $p]] < 0}} {{ lappend data_inputs $p }} }}
if {{[llength $data_inputs] > 0}} {{ set_input_delay 0.0 -clock clk $data_inputs; set_input_transition 0.02 $data_inputs }}
set_output_delay 0.0 -clock clk [all_outputs]
set_false_path -from [get_ports {{{clocks}}}]
set_load 5.0 [all_outputs]
set wns [sta::worst_slack -max]
if {{$wns > 1e20 || $wns < -1e20}} {{ puts "ELDA_LABEL_ERROR no_timing_path"; exit 2 }}
puts "ELDA_WORST_SLACK_NS $wns"
if {{[llength [find_timing_paths -path_delay max]] == 0}} {{ puts "ELDA_LABEL_ERROR no_timing_path"; exit 2 }}
proc elda_slack_at_period {{p}} {{
    create_clock -name clk -period $p [get_ports {{{clocks}}}]
    set slack [sta::worst_slack -max]
    if {{$slack > 1e20 || $slack < -1e20}} {{ error "no finite setup slack" }}
    return $slack
}}
proc elda_minimum_period {{upper}} {{
    set lo 0.0
    set hi $upper
    if {{[elda_slack_at_period $hi] < -{slack_tolerance}}} {{ error "infeasible period upper bound" }}
    while {{$hi - $lo > {period_resolution}}} {{
        set mid [expr ($hi + $lo) / 2.0]
        if {{[elda_slack_at_period $mid] >= -{slack_tolerance}}} {{ set hi $mid }} else {{ set lo $mid }}
    }}
    return [list $lo $hi [elda_slack_at_period $lo] [elda_slack_at_period $hi]]
}}
set primary [elda_minimum_period {period}]
set repeated [elda_minimum_period 137.0]
puts "ELDA_PERIOD_BRACKET_NS $primary"
puts "ELDA_PERIOD_REPEAT_NS $repeated"
puts "ELDA_MIN_PERIOD_NS [lindex $primary 1]"
if {{abs([lindex $primary 1] - [lindex $repeated 1]) > 1e-5}} {{ error "period search depends on upper bound" }}
# Clock frequency affects dynamic power. Restore the original clock before reporting it.
elda_slack_at_period {period}
{pin_dump}
set_power_activity -input -activity 0.1 -duty 0.5
report_power -digits 10
exit
"""


def label_one(row):
    import pin_timing_downstream as ptd
    folder = OUT / "labels" / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "label.json"
    identity = {"netlist_sha256": sha(row["netlist"]), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    if target.exists() and read(target)["input_identity"] == identity:
        return read(target)
    flow = pd.PLACE_TCL.format(platform=pd.PLATFORM, netlist=row["netlist"]).split("source " + str(pd.PLATFORM) + "/setRC.tcl")[0]
    pin_dump = ptd.PIN_DUMP.replace("exit\n", "")
    tcl = LABEL_TCL.format(flow=flow, platform=pd.PLATFORM, period=PERIOD_NS, clocks=" ".join(row["clock_ports"]),
                          pin_dump=pin_dump, period_resolution=PERIOD_RESOLUTION_NS, slack_tolerance=SLACK_TOLERANCE_NS)
    (folder / "label.tcl").write_text(tcl)
    run = subprocess.run([pd.OPENROAD, "-no_init", "-threads", "1", "-exit", str(folder / "label.tcl")],
                         capture_output=True, text=True, timeout=900, cwd=folder)
    log = run.stdout + run.stderr
    (folder / "label.log").write_text(log)
    if run.returncode != 0 or re.search(r"\[ERROR|ELDA_LABEL_ERROR", log):
        raise RuntimeError(f"OpenROAD failure: {row['id']}")
    value = lambda key: float(re.search(rf"^{key} (\S+)$", log, re.M)[1])
    totals = [line.split() for line in log.splitlines() if line.startswith("Total ")]
    assert len(totals) == 1
    arrivals = {n: float(v) for n, v in re.findall(r"^ELDA_PIN (\S+) (\S+)$", log, re.M)}
    order = ptd.instance_order(row["netlist"])
    assert set(order) == set(arrivals) and len(order) == len(row["graph"]["cell_types"])
    record = {"id": row["id"], "input_identity": identity,
              "min_period_ps": 1000 * value("ELDA_MIN_PERIOD_NS"),
              "period_bracket_ns": [float(v) for v in re.search(r"^ELDA_PERIOD_BRACKET_NS (.+)$", log, re.M)[1].split()],
              "period_repeat_ns": [float(v) for v in re.search(r"^ELDA_PERIOD_REPEAT_NS (.+)$", log, re.M)[1].split()],
              "internal_hpwl_um": value("ELDA_INTERNAL_HPWL_UM"),
              "dynamic_power_uW": 1e6 * (float(totals[0][1]) + float(totals[0][2])),
              "node_arrival_ps": [1000 * arrivals[n] if arrivals[n] >= 0 else None for n in order]}
    assert all(math.isfinite(record[k]) and record[k] >= 0 for k in ("min_period_ps", "internal_hpwl_um", "dynamic_power_uW"))
    write(target, record)
    return record


def label_all(workers):
    freeze()
    rows = load_jsonl(OUT / "rows.jsonl")
    labels, failures = {}, {}
    status("labeling", planned=len(rows))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(label_one, r): r["id"] for r in rows}
        for future in as_completed(futures):
            try:
                labels[futures[future]] = future.result()
            except Exception as exc:  # recorded and reported, never silently dropped
                failures[futures[future]] = repr(exc)[:300]
            if (len(labels) + len(failures)) % 100 == 0:
                status("labeling", completed=len(labels), failed=len(failures), planned=len(rows))
    write(OUT / "label_failures.json", failures)
    kept = [r for r in rows if r["id"] in labels]
    with (OUT / "dataset.jsonl").open("w") as handle:
        for r in kept:
            handle.write(json.dumps({**r, **{k: labels[r["id"]][k] for k in TASKS}}) + "\n")
    counts = dict(Counter(f"{r['source']}:{r['split']}" for r in kept))
    write(OUT / "label_audit.json", {"labeled": len(labels), "failed": len(failures), "counts": counts,
                                     "failure_reasons": dict(Counter(v[:60] for v in failures.values())),
                                     "dataset_sha256": sha(OUT / "dataset.jsonl")})
    if failures:
        raise RuntimeError(f"Labeling failed for {len(failures)} circuits; do not train on a silently reduced dataset")
    previous = {r["id"]: r for r in load_jsonl(OUT / "revision1/dataset.jsonl")}
    current = {r["id"]: r for r in load_jsonl(OUT / "dataset.jsonl")}
    assert current.keys() == previous.keys(), "Revision changed row membership"
    assert all(current[k][field] == previous[k][field] for k in current
               for field in ("graph", "internal_hpwl_um", "dynamic_power_uW")), "Non-timing labels/features changed"
    write(OUT / "timing_revision_audit.json", {
        "created_utc": now(), "revision": 2, "all_rows": len(current),
        "unchanged_graph_wirelength_power": True,
        "changed_by_more_than_1ps": [{"id": k, "previous_ps": previous[k]["min_period_ps"],
                                    "corrected_ps": current[k]["min_period_ps"]}
                                   for k in current if abs(current[k]["min_period_ps"] - previous[k]["min_period_ps"]) > 1],
        "max_repeat_difference_ps": max(1000 * abs(r["period_bracket_ns"][1] - r["period_repeat_ns"][1]) for r in labels.values()),
        "all_boundaries_bracketed": all(r["period_bracket_ns"][2] < -SLACK_TOLERANCE_NS
                                       and r["period_bracket_ns"][3] >= -SLACK_TOLERANCE_NS for r in labels.values()),
        "source_sha256": sha(__file__), "protocol_sha256": sha(OUT / "frozen_protocol.json"),
        "dataset_sha256": sha(OUT / "dataset.jsonl"),
    })
    status("labels_complete", **counts)


# ----------------------------------------------------------------------------------------
# Training and evaluation (64 real circuits; same protocol as the combinational study)
# ----------------------------------------------------------------------------------------
def data(task):
    import torch
    from train_downstream import select_unique_extra, tensors_from_rows
    rows = load_jsonl(OUT / "dataset.jsonl")
    pin = task == "node_arrival_ps"
    key = "min_period_ps" if pin else task
    items, cells, pins = tensors_from_rows([{**r, "max_arrival_ns": r[key]} for r in rows], load_specs())
    if pin:
        for item, row in zip(items, rows):
            item["node_y"] = torch.tensor([v if v is not None else 0. for v in row["node_arrival_ps"]], dtype=torch.float32)
            item["node_mask"] = torch.tensor([v is not None for v in row["node_arrival_ps"]])
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    groups = {g: ([] if g == "real_only" else select_unique_extra(real) if g == "extra_real"
                  else [r for r in items if r["source"] == g]) for g in GROUPS}
    return cells, pins, real[:64], val, test, groups


def fit_job(task, group, count, seed):
    import data_efficiency as de
    identity = {"dataset_sha256": sha(OUT / "dataset.jsonl"), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    binding = OUT / "training" / task / "input_identity.json"
    if task == "min_period_ps":
        assert read(binding) == identity, "Timing training input changed; archive stale fits first"
    de.OUT, de.data = OUT, (lambda t, budget: data(t))  # reuse the exact fit loop and numerics
    return de.fit_job(task, 64, group, count, seed)


def fit_all(workers):
    identity = {"dataset_sha256": sha(OUT / "dataset.jsonl"), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    binding = OUT / "training/min_period_ps/input_identity.json"
    if binding.exists():
        assert read(binding) == identity, "Timing training input changed; archive stale fits first"
    else:
        assert not list(binding.parent.glob("*.metadata.json")), "Unbound timing fits found"
        binding.parent.mkdir(parents=True, exist_ok=True)
        write(binding, identity)
    assert read(OUT / "timing_revision_audit.json")["unchanged_graph_wirelength_power"]
    jobs = [(t, g, c, s) for t in TASKS for g in GROUPS for c in ((0,) if g == "real_only" else COUNTS) for s in SEEDS]
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fit_job, *job) for job in jobs]):
            records.append(future.result())
            if len(records) % 20 == 0:
                status("training", completed=len(records), planned=len(jobs))
    selected = []
    for task in TASKS:
        for group in GROUPS:
            options = []
            for count in ((0,) if group == "real_only" else COUNTS):
                part = [r for r in records if (r["task"], r["group"], r["augmentation_per_batch"]) == (task, group, count)]
                options.append({"task": task, "group": group, "augmentation_per_batch": count,
                                "validation_MAE": sum(r["validation_MAE"] for r in part) / len(part)})
            selected.append(min(options, key=lambda r: (r["validation_MAE"], TIES[r["augmentation_per_batch"]])))
    write(OUT / "validation_selection.json", {"created_utc": now(), "fits": len(records), "selected": selected,
                                              "selection_frozen_before_test_scoring": True})


def evaluate():
    import numpy as np
    import torch
    import data_efficiency as de
    from train_downstream import predict as graph_predict
    identity = {"dataset_sha256": sha(OUT / "dataset.jsonl"), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    assert read(OUT / "training/min_period_ps/input_identity.json") == identity, "Evaluation input differs from timing fits"
    config = read(OUT / "frozen_protocol.json")["predictor"]
    per_seed, summary, predictions, checkpoint_hashes = [], [], [], {}
    for choice in read(OUT / "validation_selection.json")["selected"]:
        task, group, count = choice["task"], choice["group"], choice["augmentation_per_batch"]
        pin = task == "node_arrival_ps"
        cells, pins, _, _, test, _ = data(task)
        ty, tm = de.targets(test, pin)
        y = ty[tm].numpy() if pin else np.asarray([r["y"] for r in test])
        maes, r2s = [], []
        for seed in SEEDS:
            checkpoint = OUT / "training" / task / f"R64_{group}_aug{count}_seed{seed}.pt"
            checkpoint_hashes[str(checkpoint.relative_to(OUT))] = sha(checkpoint)
            obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model = de.model_for(task, len(cells), len(pins), config)
            model.load_state_dict(obj["model"])
            p = (de.predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])[tm].numpy() if pin
                 else graph_predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"]))
            maes.append(float(np.abs(p - y).mean()))
            r2s.append(float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)))
            per_seed.append({"task": task, "group": group, "seed": seed, "MAE": maes[-1], "R2": r2s[-1]})
            if not pin:
                predictions.extend({"task": task, "group": group, "augmentation_per_batch": count,
                                    "seed": seed, "id": item["id"], "family": item["family"],
                                    "y": item["y"], "prediction": float(yp)} for item, yp in zip(test, p))
        summary.append({"task": task, "group": group, "augmentation_percent": count * 100 / 16,
                        "MAE_mean": float(np.mean(maes)), "MAE_seed_SD": float(np.std(maes, ddof=1)),
                        "R2_mean": float(np.mean(r2s)), "R2_seed_SD": float(np.std(r2s, ddof=1))})
    for row in summary:
        ref = next(r for r in summary if r["task"] == row["task"] and r["group"] == "real_only")
        row["MAE_reduction_vs_real_only_percent"] = 100 * (1 - row["MAE_mean"] / ref["MAE_mean"])
    write_csv(OUT / "per_seed.csv", per_seed)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "predictions.csv", predictions)
    write(OUT / "evaluation_identity.json", {**identity, "source_sha256": sha(__file__),
                                           "validation_selection_sha256": sha(OUT / "validation_selection.json"),
                                           "checkpoint_sha256": checkpoint_hashes})
    status("complete")
    print(json.dumps(summary, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("build", "label", "fit", "evaluate", "run"))
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    if args.command in ("build", "run"):
        build()
    if args.command in ("label", "run"):
        label_all(args.workers)
    if args.command in ("fit", "run"):
        fit_all(args.workers)
    if args.command in ("evaluate", "run"):
        evaluate()


if __name__ == "__main__":
    main()
