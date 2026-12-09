"""Read existing checkpoints and label evidence; never train or select new settings."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from audit_frozen import HERE, read, sha, write, write_csv, w1
from build_downstream import load_jsonl
import sequential_downstream as seq
import unstitched_downstream as comb
from train_downstream import Predictor, predict

OUT = seq.OUT / "wirelength_audit"


def distributions():
    results = {}
    for study, module in (("sequential", seq), ("combinational_unstitched", comb)):
        rows = load_jsonl(module.OUT / "dataset.jsonl")
        _, _, base, val, test, groups = module.data("internal_hpwl_um")
        by_id = {r["id"]: r for r in rows}
        subsets = {"base64": base, "val": val, "test": test, **{g: groups[g] for g in seq.GROUPS[1:]}}
        stats = {}
        for source, items in subsets.items():
            part = [by_id[r["id"]] for r in items]
            fields = {
                "cells": [len(r["graph"]["cell_types"]) for r in part],
                "edges": [len(r["graph"]["edges"]) for r in part],
                "edges_per_cell": [len(r["graph"]["edges"]) / len(r["graph"]["cell_types"]) for r in part],
                "inputs": [r["graph"]["globals"][2] for r in part],
                "outputs": [r["graph"]["globals"][3] for r in part],
                "largest_component_fraction": [r["graph"]["globals"][7] for r in part],
                "internal_hpwl_um": [r["internal_hpwl_um"] for r in part],
            }
            stats[source] = {"n": len(part), "zero_edges": sum(not r["graph"]["edges"] for r in part),
                             "zero_hpwl": sum(r["internal_hpwl_um"] == 0 for r in part),
                             "zero_edges_large_ge60_cells": sum(not r["graph"]["edges"] and len(r["graph"]["cell_types"]) >= 60 for r in part),
                             "quantiles_0_10_50_90_100": {k: np.quantile(v, [0, .1, .5, .9, 1]).tolist() for k, v in fields.items()}}
            if source in ("elda_single", "frequency_single"):
                stats[source]["W1_internal_hpwl_vs_test"] = w1(fields["internal_hpwl_um"], [r["y"] for r in test])
        results[study] = {"dataset_sha256": sha(module.OUT / "dataset.jsonl"), "subsets": stats}
    write(OUT / "distributions.json", results)


def checkpoint_audit():
    torch.set_num_threads(2)
    summaries, prediction_rows = [], []
    for study, module in (("sequential", seq), ("combinational_unstitched", comb)):
        config = read(module.OUT / "frozen_protocol.json")["predictor"]
        cells, pins, base, val, test, groups = module.data("internal_hpwl_um")
        for group in seq.GROUPS:
            for count in ((0,) if group == "real_only" else seq.COUNTS):
                scores = defaultdict(list)
                metadata = []
                for seed in seq.SEEDS:
                    path = module.OUT / "training/internal_hpwl_um" / f"R64_{group}_aug{count}_seed{seed}.pt"
                    # The older placement fit loop omitted R64 in its checkpoint names.
                    if not path.exists():
                        path = path.with_name(f"{group}_aug{count}_seed{seed}.pt")
                    obj = torch.load(path, map_location="cpu", weights_only=False)
                    model = Predictor(len(cells), len(pins), config["hidden"], config["layers"])
                    model.load_state_dict(obj["model"])
                    meta = read(path.with_suffix(".metadata.json"))
                    metadata.append(meta)
                    assert meta["checkpoint_sha256"] == sha(path)
                    for split, items in (("val", val), ("test", test)):
                        y = np.asarray([r["y"] for r in items])
                        p = predict(model, items, obj["scalers"], obj["ymean"], obj["ystd"])
                        scores[split].append(float(np.abs(y - p).mean()))
                        for item, yp in zip(items, p):
                            prediction_rows.append({"study": study, "group": group, "count": count, "seed": seed,
                                                    "split": split, "id": item["id"], "family": item["family"],
                                                    "y": item["y"], "prediction": float(yp)})
                summaries.append({"study": study, "group": group, "augmentation_per_batch": count,
                                  "validation_MAE_mean": float(np.mean(scores["val"])),
                                  "test_MAE_mean": float(np.mean(scores["test"])),
                                  "test_MAE_seed_SD": float(np.std(scores["test"], ddof=1)),
                                  "selected_steps": json.dumps([m["selected_step"] for m in metadata]),
                                  "metadata_validation_difference": max(abs(m["validation_MAE"] - s) for m, s in zip(metadata, scores["val"]))})
    write_csv(OUT / "all_ratios.csv", summaries)
    write_csv(OUT / "all_ratio_predictions.csv", prediction_rows)
    print(json.dumps(summaries, indent=2), flush=True)


def leakage():
    rows = load_jsonl(seq.OUT / "dataset.jsonl")
    contents = defaultdict(list)
    for row in rows:
        contents[sha(row["netlist"])].append(row)
    cross = [{"sha256": key, "rows": [{k: r[k] for k in ("id", "source", "split", "family")} for r in part]}
             for key, part in contents.items() if len({r["split"] for r in part}) > 1]
    write(OUT / "exact_netlist_cross_split_duplicates.json", {"duplicates": cross,
          "note": "Original fingerprints omit some features and do not guarantee byte-identity separation. Report duplicate-exclusion sensitivity separately; do not silently change frozen original results."})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    distributions()
    leakage()
    checkpoint_audit()
