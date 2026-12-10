#!/usr/bin/env python3
"""Export real partitions through the frozen ELDA schema and strict exporter.

Uses local data and library only; does not generate samples or load a model.
Run in the existing autograph environment. Outputs retain family and split IDs.
"""
from __future__ import annotations

import argparse
import csv
import json
import io
import random
import subprocess
import sys
from pathlib import Path

from audit_frozen import HF, REPO, WORK, read, sha, write
from stitch_sta_pilot import LIBERTY, library_cells, read_module

DATA = WORK / "data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD"
AUDIT = REPO / "paper/results/source_net_v61/phase4g_source_clean_manifest/strict_no_cross_duplicate_splits/v61_object_sequence_cross_split_audit.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val", "test"], default="train")
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261024)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--liberty", type=Path, default=LIBERTY)
    p.add_argument("--read-timeout", type=float, default=2.0)
    p.add_argument("--per-family-limit", type=int, default=16)
    p.add_argument("--max-attempts", type=int, default=20000)
    args = p.parse_args()
    if (args.out / "real_manifest.jsonl").exists():
        raise SystemExit("Output already contains a real manifest; select a fresh output directory")
    sys.path[:0] = [str(REPO), str(REPO / "tools")]
    import torch
    from elda.datamodules.data.circuit_source_net_tokenizer import CircuitSourceNetTokenizer
    from elda.datamodules.data.circuit_pin_slot_tokenizer import PinSlotSpec
    from tools.export_assembled_graph_netlist import load_mapping, parse_liberty_pin_specs
    from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict

    # This historical audit was computed against the actual checkpoint lineage.
    # Never use only the later strict training list to exclude test duplicates.
    duplicates = set()
    for group in read(AUDIT)["cross_split_groups"]:
        by_split = group["paths_by_split"]
        if args.split == "test" and (by_split.get("train") or by_split.get("val")):
            duplicates.update(by_split.get("test", []))
        if args.split == "val" and by_split.get("train"):
            duplicates.update(by_split.get("val", []))
    inv = {r["Design ID"]: r for r in csv.DictReader((HF / "manifests/design_inventory.csv").open())}
    paths = [Path(s) for s in (DATA / f"{args.split}_source_clean.txt").read_text().splitlines() if s and s not in duplicates]
    # Round robin families, preserving a broad sample of the real split.
    rng = random.Random(args.seed)
    grouped = {}
    for path in paths:
        design = path.stem.rsplit("__p", 1)[0]
        if design in inv and inv[design]["Split"] == args.split:
            grouped.setdefault(inv[design]["Base family"], []).append(path)
    for items in grouped.values():
        rng.shuffle(items)
    family_order = list(grouped)
    rng.shuffle(family_order)
    ordered_paths = []
    while grouped:
        for family in family_order:
            if family in grouped:
                ordered_paths.append(grouped[family].pop())
                if not grouped[family]:
                    del grouped[family]
    paths = ordered_paths
    labels = load_mapping(DATA / "mapping_v61.txt")
    liberty = parse_liberty_pin_specs(args.liberty)
    pins = {k: PinSlotSpec(inputs=v["inputs"], outputs=v["outputs"], min_required_outputs=1 if v["outputs"] else 0)
            for k, v in liberty.items()}
    meta = torch.load(DATA / "meta.pt", map_location="cpu", weights_only=False)
    tokenizer = CircuitSourceNetTokenizer(max_length=24576, net_id=139, boundary_stub_id=140,
                                         label_to_cell=labels, pin_specs=pins)
    tokenizer.set_num_nodes(int(meta["max_num_nodes"]))
    tokenizer.set_pin_name_vocab(list(meta["pin_name_vocab"]))
    tokenizer.set_num_node_and_edge_types(len(meta["cell_type_vocab"]), 0)
    known, sequential = library_cells(args.liberty)
    args.out.mkdir(parents=True, exist_ok=True)
    attempted, eligible = [], []
    family_counts = {}
    for path in paths:
        if len(eligible) >= args.count or len(attempted) >= args.max_attempts:
            break
        row = {"source_graph": str(path), "split": args.split}
        try:
            design = path.stem.rsplit("__p", 1)[0]
            if design not in inv or inv[design]["Split"] != args.split:
                raise ValueError("unresolved_design_or_split")
            row.update(design=design, family=inv[design]["Base family"])
            if family_counts.get(row["family"], 0) >= args.per_family_limit:
                continue
            raw = subprocess.run(["cat", "--", str(path)], capture_output=True, check=True, timeout=args.read_timeout).stdout
            graph = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
            names = {labels.get(int(i), "") for i in graph.x.reshape(-1).tolist() if int(i) not in (139, 140)}
            if names & sequential:
                raise ValueError("sequential_cell")
            sequence = tokenizer(graph)
            graph = tokenizer.decode(sequence)
            records, drivers, loads, summary, multi = build_strict_records(
                graph, net_id=139, boundary_stub_id=140, label_to_cell=labels, liberty=liberty, multidriver_policy="error")
            if multi or any(summary.get(k, 0) for k in ("strict_missing_required_input_pins", "strict_missing_min_output_count", "deterministic_split_count")):
                raise ValueError("strict_export_failure")
            destination = args.out / f"real_{len(eligible):05d}.v"
            emit_strict(records, drivers, loads, output_path=destination, module_name="real_partition", liberty=liberty, multidriver_policy="error")
            module = read_module(destination, known, sequential)
            if min(len(module["inputs"]), len(module["outputs"])) < 4:
                destination.unlink()
                raise ValueError("insufficient_bridge_ports")
            row.update(path=str(destination.resolve()), eligible=True, reason="", sha256=sha(destination),
                       source_graph_sha256=__import__("hashlib").sha256(raw).hexdigest(), cell_count=module["instances"])
            eligible.append(row.copy())
            family_counts[row["family"]] = family_counts.get(row["family"], 0) + 1
            with (args.out / "real_manifest.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if len(eligible) % 16 == 0:
                print(json.dumps({"eligible": len(eligible), "attempted": len(attempted) + 1, "families": len(family_counts), "split": args.split}), flush=True)
        except subprocess.TimeoutExpired:
            row.update(eligible=False, reason="artifact_read_timeout", eligibility_unknown=True)
        except (ValueError, KeyError, FileNotFoundError, subprocess.CalledProcessError) as e:
            row.update(eligible=False, reason=str(e))
        attempted.append(row)
    for filename, rows in (("real_manifest.jsonl", eligible), ("eligibility_manifest.jsonl", attempted)):
        (args.out / filename).write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(args.out / "summary.json", {"split": args.split, "eligible": len(eligible), "attempted": len(attempted),
          "historical_overlap_paths_removed": len(duplicates), "available_paths_after_overlap_exclusion": len(paths),
          "split_sha256": sha(DATA / f"{args.split}_source_clean.txt"), "historical_overlap_audit_sha256": sha(AUDIT),
          "liberty_sha256": sha(args.liberty), "seed": args.seed})
    if len(eligible) < args.count:
        raise SystemExit(f"Only {len(eligible)} eligible real partitions; requested {args.count}")


if __name__ == "__main__":
    main()
