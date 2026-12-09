#!/usr/bin/env python3
"""Fixed-pool, size-matched augmentation and independent STA labels. Stdlib only."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, REPO, read, sha, write
from stitch_sta_pilot import LIBERTY, label_sta, library_cells, read_module


def load_specs():
    spec = importlib.util.spec_from_file_location("rebuttal_liberty", REPO / "circuit_kahypar/liberty.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_liberty_pin_specs(LIBERTY)


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def graph_signature(types, numeric, edges):
    labels = [hashlib.sha256(json.dumps([t, f[:5]], sort_keys=True).encode()).hexdigest() for t, f in zip(types, numeric)]
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for u, v, sp, dp in edges:
        incoming[v].append((u, sp, dp))
        outgoing[u].append((v, sp, dp))
    for _ in range(8):
        labels = [hashlib.sha256(json.dumps([labels[i], sorted((labels[j], a, b) for j, a, b in incoming[i]),
                   sorted((labels[j], a, b) for j, a, b in outgoing[i])]).encode()).hexdigest() for i in range(len(types))]
    return hashlib.sha256(json.dumps(sorted(Counter(labels).items())).encode()).hexdigest()


def stitch_graph(modules, destination, specs, rng, bridge_cap):
    definitions, declarations, top_inputs, top_outputs, calls, seams = [], [], [], [], [], []
    interfaces = []
    for m in modules:
        ins, outs = list(m["inputs"]), list(m["outputs"])
        rng.shuffle(ins)
        rng.shuffle(outs)
        interfaces.append((ins, outs))
    widths = [min(bridge_cap, len(interfaces[i][1]), len(interfaces[i + 1][0])) for i in range(len(modules) - 1)]
    all_cells, all_conns = [], []
    for i, (module, (inputs, outputs)) in enumerate(zip(modules, interfaces)):
        name = f"reused_stage_{i}"
        # Declaration order has no logical effect; original module body is unchanged.
        definitions.append(f"module {name}({', '.join(module['inputs'] + module['outputs'])});\n{module['body']}\nendmodule\n")
        boundary, conns = {}, []
        for j, pin in enumerate(inputs):
            if i and j < widths[i - 1]:
                net = f"s{i-1}_out{j}"
                seams.append({"from_stage": i - 1, "from_pin": interfaces[i - 1][1][j], "to_stage": i, "to_pin": pin, "net": net})
            else:
                net = f"s{i}_in{j}"
                top_inputs.append(net)
                declarations.append(f"  input {net};")
            boundary[pin] = net
            conns.append(f".{pin}({net})")
        for j, pin in enumerate(outputs):
            net = f"s{i}_out{j}"
            if i < len(modules) - 1 and j < widths[i]:
                declarations.append(f"  wire {net};")
            else:
                top_outputs.append(net)
                declarations.append(f"  output {net};")
            boundary[pin] = net
            conns.append(f".{pin}({net})")
        calls.append(f"  {name} stage_{i}({', '.join(conns)});")
        parsed = re.findall(r'^\s*(\w+)\s+(\w+)\s*\((.*?)\)\s*;', module["body"], re.M | re.S)
        for ctype, instance, content in parsed:
            if ctype not in specs:
                raise ValueError(f"Unknown instance: {ctype}")
            pin_conns = {}
            for pin, local in re.findall(r'\.(\w+)\s*\(\s*([^()]*)\s*\)', content):
                local = local.strip()
                if not local:
                    continue
                net = local if local.startswith("1'b") else boundary.get(local, f"stage_{i}/{local}")
                pin_conns[pin] = net
            all_cells.append(ctype)
            all_conns.append(pin_conns)
    top = f"module rebuttal_stitch({', '.join(top_inputs + top_outputs)});\n" + "\n".join(declarations + calls) + "\nendmodule\n"
    destination.write_text("\n".join(definitions) + top)
    assert len(all_cells) == sum(m["instances"] for m in modules)
    drivers, loads = {}, defaultdict(list)
    for i, (ctype, conns) in enumerate(zip(all_cells, all_conns)):
        for pin in specs[ctype]["outputs"]:
            if pin in conns:
                net = conns[pin]
                if net in drivers:
                    raise ValueError("Multiple cell drivers")
                drivers[net] = (i, pin)
        for pin in specs[ctype]["inputs"]:
            if pin not in conns:
                raise ValueError("Unassigned input pin")
            loads[conns[pin]].append((i, pin))
    features = [[0.] * 8 for _ in all_cells]
    for i, ctype in enumerate(all_cells):
        features[i][0] = len(specs[ctype]["inputs"])
        features[i][1] = len(specs[ctype]["outputs"])
    edges = []
    for net, targets in loads.items():
        for v, pin in targets:
            if net in drivers:
                u, outpin = drivers[net]
                edges.append([u, v, outpin, pin])
                features[u][4] += 1
            elif net in top_inputs:
                features[v][2] += 1
            elif net in {"1'b0", "1'b1"}:
                features[v][3] += 1
            else:
                raise ValueError("Undriven input net: " + net)
    for net in top_outputs:
        if net not in drivers:
            raise ValueError("Output lacks cell driver")
        features[drivers[net][0]][5] += 1
    indeg, children, depth = [0] * len(all_cells), defaultdict(list), [1] * len(all_cells)
    for u, v, _, _ in edges:
        indeg[v] += 1
        children[u].append(v)
    queue = deque(i for i, n in enumerate(indeg) if not n)
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        for v in children[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indeg[v] -= 1
            if not indeg[v]:
                queue.append(v)
    if visited != len(all_cells):
        raise ValueError("Combinational cycle")
    for i, d in enumerate(depth):
        features[i][6] = d
        features[i][7] = sum(v == i for _, v, _, _ in edges)
    histogram = dict(Counter(all_cells))
    undirected = defaultdict(set)
    for u, v, _, _ in edges:
        undirected[u].add(v)
        undirected[v].add(u)
    seen, largest = set(), 0
    for i in range(len(all_cells)):
        if i in seen:
            continue
        stack, count = [i], 0
        seen.add(i)
        while stack:
            u = stack.pop()
            count += 1
            for v in undirected[u] - seen:
                seen.add(v)
                stack.append(v)
        largest = max(largest, count)
    graph = {"cell_types": all_cells, "node_features": features, "edges": edges,
             "globals": [len(all_cells), len(edges), len(top_inputs), len(top_outputs), max(depth), sum(depth) / len(depth),
                         max((f[4] for f in features), default=0), largest / len(all_cells)], "histogram": histogram}
    graph["structure_fingerprint"] = graph_signature(all_cells, features, edges)
    recipe = {"stages": len(modules), "cells": len(all_cells), "seams": seams, "netlist_sha256": sha(destination),
              "components": [{"path": m["path"], "sha256": m["sha256"], **m["provenance"]} for m in modules]}
    return graph, recipe


def budget_recipe(pool, rng, settings, used):
    low = math.ceil(settings["target_cells"] * (1 - settings["relative_tolerance"]))
    high = math.floor(settings["target_cells"] * (1 + settings["relative_tolerance"]))
    for trial in range(10000):
        order = list(range(len(pool)))
        rng.shuffle(order)
        chosen, count = [], 0
        for i in order:
            n = pool[i]["instances"]
            if count + n > high:
                continue
            chosen.append(i)
            count += n
            if count >= low and len(chosen) >= settings["min_components"]:
                key = tuple(chosen)
                if key not in used:
                    used.add(key)
                    return [pool[j] for j in chosen], trial + 1
                break
            if len(chosen) >= settings["max_components"]:
                break
    raise ValueError("No distinct budget-matched recipe after 10000 structural attempts")


def label_job(row):
    folder = Path(row["netlist"]).parent
    result = {**row, **label_sta(Path(row["netlist"]), LIBERTY, folder)}
    write(folder / "label.json", {k: v for k, v in result.items() if k != "graph"})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "run_20261025")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    out = args.root / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.jsonl").exists():
        raise SystemExit("Dataset already exists; use a new run root")
    protocol = read(HERE / "downstream_protocol.yaml")
    write(out / "frozen_protocol.json", protocol)
    specs = load_specs()
    known, sequential = library_cells(LIBERTY)
    rows, real_modules, rejections = [], {}, []
    family_sets = {}
    rng = random.Random(protocol["augmentation"]["seed"])
    for split in ("train", "val", "test"):
        entries = load_jsonl(args.root / f"real_{split}/real_manifest.jsonl")
        family_sets[split] = {r["family"] for r in entries}
        real_modules[split] = []
        for i, entry in enumerate(entries):
            module = read_module(entry["path"], known, sequential)
            module["provenance"] = entry
            real_modules[split].append(module)
            folder = out / f"real_{split}_{i:04d}"
            folder.mkdir(exist_ok=True)
            graph, recipe = stitch_graph([module], folder / "design.v", specs, rng, protocol["augmentation"]["bridge_cap"])
            write(folder / "recipe.json", recipe)
            rows.append({"id": f"real_{split}_{i:04d}", "source": "real", "split": split, "family": entry["family"],
                         "family_sources": [entry["family"]], "netlist": str((folder / "design.v").resolve()), "recipe": str(folder / "recipe.json"), "graph": graph})
    assert not (family_sets["train"] & family_sets["test"] or family_sets["train"] & family_sets["val"] or family_sets["val"] & family_sets["test"])
    # Conservatively exclude WL-colliding train/val circuits against held-out data;
    # this is an additional structural guard, not a functional-equivalence claim.
    test_signatures = {r["graph"]["structure_fingerprint"] for r in rows if r["split"] == "test"}
    val_signatures = {r["graph"]["structure_fingerprint"] for r in rows if r["split"] == "val"}
    filtered = []
    for r in rows:
        forbidden = test_signatures | val_signatures if r["split"] == "train" else test_signatures if r["split"] == "val" else set()
        if r["graph"]["structure_fingerprint"] in forbidden:
            rejections.append({"id": r["id"], "reason": "heldout_structural_fingerprint_collision"})
        else:
            filtered.append(r)
    rows = filtered
    retained_train = [r for r in rows if r["split"] == "train"]
    if len(retained_train) < 544:
        raise ValueError("Need at least 512 real supervised candidates and 32 real stitching components")
    train_id_to_module = {f"real_train_{i:04d}": m for i, m in enumerate(real_modules["train"])}
    real_stitch_pool = [train_id_to_module[r["id"]] for r in retained_train[512:]]
    for group in ("real_stitch", "frequency_stitch", "elda_stitch"):
        if group == "real_stitch":
            pool = real_stitch_pool
        else:
            name = "FrequencySampler" if group == "frequency_stitch" else "ELDA"
            entries = [r for r in load_jsonl(HERE / f"pilot_fullpool_v3/{name}/pool_manifest.jsonl") if r["eligible"]]
            pool = []
            for entry in entries:
                module = read_module(entry["path"], known, sequential)
                module["provenance"] = entry
                pool.append(module)
        used = set()
        attempts, accepted = 0, 0
        while accepted < protocol["augmentation"]["count"]:
            modules, trials = budget_recipe(pool, rng, protocol["augmentation"], used)
            folder = out / f"{group}_{attempts:04d}"
            folder.mkdir(exist_ok=True)
            graph, recipe = stitch_graph(modules, folder / "design.v", specs, rng, protocol["augmentation"]["bridge_cap"])
            recipe["structural_sampling_trials"] = trials
            write(folder / "recipe.json", recipe)
            attempts += 1
            if graph["structure_fingerprint"] in test_signatures | val_signatures:
                rejections.append({"id": f"{group}_{attempts-1:04d}", "reason": "heldout_structural_fingerprint_collision"})
                continue
            rows.append({"id": f"{group}_{attempts-1:04d}", "source": group, "split": "augmentation", "family": None,
                         "family_sources": sorted({m["provenance"]["family"] for m in modules if "family" in m["provenance"]}),
                         "netlist": str((folder / "design.v").resolve()), "recipe": str(folder / "recipe.json"), "graph": graph})
            accepted += 1
        print(json.dumps({"constructed": group, "pool_components": len(pool), "samples": accepted}), flush=True)
    write(out / "construction_audit.json", {"family_counts": {k: len(v) for k, v in family_sets.items()},
          "family_disjoint": True, "rejections": rejections, "protocol_sha256": sha(HERE / "downstream_protocol.yaml"),
          "liberty_sha256": sha(LIBERTY), "planned_counts": dict(Counter((r["source"] + ":" + r["split"]) for r in rows))})
    started = time.monotonic()
    labeled, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(label_job, row): row["id"] for row in rows}
        for future in as_completed(futures):
            result = future.result()
            (labeled if result["status"] == "ok" else failures).append(result)
            if (len(labeled) + len(failures)) % 64 == 0:
                print(json.dumps({"sta_done": len(labeled) + len(failures), "sta_ok": len(labeled), "elapsed": time.monotonic() - started}), flush=True)
    labeled.sort(key=lambda r: r["id"])
    with (out / "dataset.jsonl").open("w") as f:
        for row in labeled:
            f.write(json.dumps(row) + "\n")
    with (out / "downstream_manifest.jsonl").open("w") as f:
        for row in sorted(labeled + failures, key=lambda r: r["id"]):
            f.write(json.dumps({k: v for k, v in row.items() if k != "graph"}) + "\n")
    write(out / "label_audit.json", {"planned": len(rows), "successful": len(labeled), "failures": [{k: v for k, v in r.items() if k != "graph"} for r in failures],
                                    "elapsed_seconds": time.monotonic() - started, "successful_counts": dict(Counter(r["source"] + ":" + r["split"] for r in labeled))})
    print(json.dumps({"dataset": str(out / "dataset.jsonl"), "successful": len(labeled), "failed": len(failures)}), flush=True)


if __name__ == "__main__":
    main()
