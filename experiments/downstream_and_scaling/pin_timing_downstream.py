"""Pin-level (per-cell) arrival-time prediction after placement, TimingGCN-style node regression.

Label: for every cell, the worst (max rise/fall) arrival at its driven output pins, from
OpenSTA inside OpenROAD after the placement study's floorplan/placement and
placement-estimated wire parasitics. Same netlists, splits, groups, mixing grid, seeds and
selection rule as the unstitched study; the encoder is the study's predictor with a
per-node output head. No generator calls.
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

import placement_downstream as pd
from audit_frozen import HERE, read, sha, write, write_csv
from build_downstream import load_jsonl, load_specs

SOURCE = HERE / "run_20261030_unstitched"
OUT = HERE / "run_20261030_pin_timing"
GROUPS = ("real_only", "frequency_single", "elda_single", "extra_real")
SEEDS, COUNTS, TIES = pd.SEEDS, pd.COUNTS, pd.TIES

PIN_DUMP = """foreach inst [$block getInsts] {
  set best -1
  foreach it [$inst getITerms] {
    if {[$it isOutputSignal] && [$it getNet] != "NULL"} {
      set pin [sta::find_pin [$inst getName]/[[$it getMTerm] getName]]
      foreach prop {arrival_max_rise arrival_max_fall} { set a [get_property $pin $prop]; if {$a ne "" && $a > $best} { set best $a } }
    }
  }
  puts "ELDA_PIN [$inst getName] $best"
}
exit
"""


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status(stage, **extra):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **extra})


def freeze():
    OUT.mkdir(exist_ok=True)
    source = read(SOURCE / "frozen_protocol.json")
    protocol = {
        "name": "ELDA pin-level post-placement arrival prediction (unstitched augmentation)",
        "client_date": "2026-10-30", "exploratory": True,
        "prior_observation": "Graph-level unstitched outcomes observed; one-netlist label-extraction pilot only. No pin-level predictor outcomes observed at freeze.",
        "label": "Per cell: max of arrival_max_rise/fall over driven output pins (ps), OpenSTA in OpenROAD after the placement-study flow with placement-estimated parasitics; same constraints.",
        "flow": read(HERE / "run_20261030_placement/frozen_protocol.json")["flow"],
        "model": "Placement-study encoder (hidden 64, 4 layers) with a per-node head on [node embedding, graph globals]; MSE on standardized node targets.",
        "metric": "Node-pooled MAE (ps) and R2 on the 256 held-out real test circuits; selection by node-pooled validation MAE.",
        "predictor": source["predictor"], "groups": list(GROUPS), "augmentation_per_batch_grid": list(COUNTS), "seeds": list(SEEDS),
        "selection": source["selection"], "source_dataset_sha256": sha(SOURCE / "dataset.jsonl"),
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        assert {k: v for k, v in read(target).items() if k != "created_utc"} == protocol, "Frozen protocol mismatch"
    else:
        write(target, {**protocol, "created_utc": now()})


def instance_order(netlist):
    """Instance names in graph-node order (the order stitch_graph parses the stage module)."""
    text = Path(netlist).read_text()
    stage = re.search(r"\bmodule\s+reused_stage_0\s*\([^;]*\);(.*?)\bendmodule\b", text, re.S)[1]
    return [f"stage_0/{name}" for _, name, _ in re.findall(r"^\s*(\w+)\s+(\w+)\s*\((.*?)\)\s*;", stage, re.M | re.S)]


def label_one(row):
    folder = OUT / "labels" / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "label.json"
    identity = {"netlist_sha256": sha(row["netlist"]), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    if target.exists() and read(target)["input_identity"] == identity:
        return read(target)
    flow = pd.PLACE_TCL.format(platform=pd.PLATFORM, netlist=row["netlist"]).split("set_power_activity")[0]
    (folder / "pin.tcl").write_text(flow + PIN_DUMP)
    run = subprocess.run([pd.OPENROAD, "-no_init", "-threads", "1", "-exit", str(folder / "pin.tcl")],
                         capture_output=True, text=True, timeout=600, cwd=folder)
    log = run.stdout + run.stderr
    (folder / "pin.log").write_text(log)
    assert run.returncode == 0 and not re.search(r"\[ERROR", log), f"OpenROAD failure: {row['id']}"
    arrivals = {name: float(value) for name, value in re.findall(r"^ELDA_PIN (\S+) (\S+)$", log, re.M)}
    order = instance_order(row["netlist"])
    assert len(order) == len(row["graph"]["cell_types"]) == len(arrivals) and set(order) == set(arrivals)
    node_ps = [1000 * arrivals[n] if arrivals[n] >= 0 else None for n in order]
    assert all(v is None or (math.isfinite(v) and v >= 0) for v in node_ps)
    record = {"id": row["id"], "input_identity": identity, "node_arrival_ps": node_ps,
              "unlabeled_nodes": sum(v is None for v in node_ps)}
    write(target, record)
    return record


def label_all(workers):
    freeze()
    rows = load_jsonl(SOURCE / "dataset.jsonl")
    status("labeling", planned=len(rows))
    labels, failures = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(label_one, row): row["id"] for row in rows}
        for future in as_completed(futures):
            try:
                labels[futures[future]] = future.result()
            except Exception as exc:
                failures[futures[future]] = repr(exc)[:300]
    write(OUT / "label_failures.json", failures)
    assert not failures, f"{len(failures)} labeling failures"
    with (OUT / "dataset.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps({**row, "node_arrival_ps": labels[row["id"]]["node_arrival_ps"]}) + "\n")
    write(OUT / "label_audit.json", {"labeled": len(labels), "failed": 0, "dataset_sha256": sha(OUT / "dataset.jsonl"),
                                     "unlabeled_nodes": sum(r["unlabeled_nodes"] for r in labels.values()),
                                     "labeled_nodes": sum(len(r["node_arrival_ps"]) - r["unlabeled_nodes"] for r in labels.values())})
    status("labels_complete", labeled=len(labels))


def data():
    import torch
    from train_downstream import select_unique_extra, tensors_from_rows
    rows = load_jsonl(OUT / "dataset.jsonl")
    items, cells, pins = tensors_from_rows([{**r, "max_arrival_ns": r["placed_arrival_ps"]} for r in rows], load_specs())
    for item, row in zip(items, rows):
        values = row["node_arrival_ps"]
        item["node_y"] = torch.tensor([v if v is not None else 0. for v in values], dtype=torch.float32)
        item["node_mask"] = torch.tensor([v is not None for v in values])
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    val = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    assert len(real) == 765 and len(val) == 192 and len(test) == 256
    groups = {g: ([] if g == "real_only" else select_unique_extra(real) if g == "extra_real"
                  else [r for r in items if r["source"] == g]) for g in GROUPS}
    return cells, pins, real[:64], val, test, groups


def node_model(cells, pins, config):
    import torch
    from torch import nn
    from train_downstream import Predictor

    class NodePredictor(Predictor):
        def __init__(self):
            super().__init__(cells, pins, config["hidden"], config["layers"])
            self.head = nn.Sequential(nn.Linear(config["hidden"] + 8, config["hidden"]), nn.ReLU(), nn.Linear(config["hidden"], 1))

        def forward(self, batch):
            types, features, edges, pin_ids, membership, glob, counts = batch
            h = self.cell(types) + self.numeric(features)
            src, dst = edges
            edge = torch.cat((self.pin(pin_ids[0]), self.pin(pin_ids[1])), dim=1)
            fin = torch.bincount(dst, minlength=len(h)).clamp(min=1).unsqueeze(1)
            fout = torch.bincount(src, minlength=len(h)).clamp(min=1).unsqueeze(1)
            for se, fw, rv, norm, edge_proj in zip(self.self_msg, self.forward_msg, self.reverse_msg, self.norms, self.edge):
                ep = edge_proj(edge)
                forward, reverse = torch.zeros_like(h), torch.zeros_like(h)
                forward.index_add_(0, dst, torch.relu(fw(h[src]) + ep))
                reverse.index_add_(0, src, torch.relu(rv(h[dst]) + ep))
                h = torch.relu(norm(se(h) + forward / fin + reverse / fout))
            return self.head(torch.cat((h, glob[membership]), dim=1)).squeeze(1)

    return NodePredictor()


def node_targets(items):
    import torch
    return torch.cat([r["node_y"] for r in items]), torch.cat([r["node_mask"] for r in items])


def predict_nodes(model, items, scalers, ymean, ystd):
    import torch
    from train_downstream import pack
    model.eval()
    with torch.no_grad():
        return torch.cat([model(pack(items[i:i + 32], *scalers)) * ystd + ymean for i in range(0, len(items), 32)])


def fit_job(group, count, seed):
    import numpy as np
    import torch
    from torch import nn
    from train_downstream import pack
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    output = OUT / "training" / f"R64_{group}_aug{count}_seed{seed}.pt"
    if output.with_suffix(".metadata.json").exists():
        return read(output.with_suffix(".metadata.json"))
    cells, pins, base, val, _, groups = data()
    config = read(OUT / "frozen_protocol.json")["predictor"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.cat([r["numeric"] for r in base])
    g = torch.stack([r["globals"] for r in base])
    scalers = (x.mean(0), x.std(0, unbiased=False).clamp(min=.1), g.mean(0), g.std(0, unbiased=False).clamp(min=.1))
    by, bm = node_targets(base)
    ymean, ystd = float(by[bm].mean()), max(float(by[bm].std()), .01)
    model = node_model(len(cells), len(pins), config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    vy, vm = node_targets(val)
    best, best_step, best_state = float("inf"), 0, None
    begin = time.monotonic()
    for step in range(1, config["max_steps"] + 1):
        model.train()
        chosen = rng.choices(base, k=16 - count) + (rng.choices(groups[group], k=count) if count else [])
        ty, tm = node_targets(chosen)
        pred = model(pack(chosen, *scalers))
        loss = nn.functional.mse_loss(pred[tm], (ty[tm] - ymean) / ystd)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % config["validation_interval"] == 0 or step == config["max_steps"]:
            mae = float((predict_nodes(model, val, scalers, ymean, ystd)[vm] - vy[vm]).abs().mean())
            if mae < best:
                best, best_step = mae, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "scalers": scalers, "ymean": ymean, "ystd": ystd, "best_step": best_step}, output)
    obj = {"group": group, "augmentation_per_batch": count, "seed": seed, "validation_node_MAE_ps": best,
           "selected_step": best_step, "training_seconds": time.monotonic() - begin,
           "parameter_count": sum(p.numel() for p in model.parameters()), "checkpoint_sha256": sha(output)}
    write(output.with_suffix(".metadata.json"), obj)
    return obj


def fit_all(workers):
    freeze()
    assert read(OUT / "label_audit.json")["dataset_sha256"] == sha(OUT / "dataset.jsonl")
    jobs = [(g, c, s) for g in GROUPS for c in ((0,) if g == "real_only" else COUNTS) for s in SEEDS]
    status("training", planned=len(jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [f.result() for f in as_completed([pool.submit(fit_job, *job) for job in jobs])]
    selected = []
    for group in GROUPS:
        options = []
        for count in ((0,) if group == "real_only" else COUNTS):
            part = [r for r in records if (r["group"], r["augmentation_per_batch"]) == (group, count)]
            options.append({"group": group, "augmentation_per_batch": count,
                            "validation_node_MAE_ps": sum(r["validation_node_MAE_ps"] for r in part) / len(part)})
        selected.append(min(options, key=lambda r: (r["validation_node_MAE_ps"], TIES.get(r["augmentation_per_batch"], 0))))
    write(OUT / "validation_selection.json", {"created_utc": now(), "fits": len(records), "selected": selected,
                                              "selection_frozen_before_test_scoring": True})
    status("validation_selected", fits=len(records))


def evaluate():
    import numpy as np
    import torch
    torch.set_num_threads(4)
    cells, pins, _, _, test, _ = data()
    config = read(OUT / "frozen_protocol.json")["predictor"]
    ty, tm = node_targets(test)
    y = ty[tm].numpy()
    per_seed, summary = [], []
    for choice in read(OUT / "validation_selection.json")["selected"]:
        group, count = choice["group"], choice["augmentation_per_batch"]
        for seed in SEEDS:
            path = OUT / "training" / f"R64_{group}_aug{count}_seed{seed}.pt"
            obj = torch.load(path, map_location="cpu", weights_only=False)
            model = node_model(len(cells), len(pins), config)
            model.load_state_dict(obj["model"])
            p = predict_nodes(model, test, obj["scalers"], obj["ymean"], obj["ystd"])[tm].numpy()
            per_seed.append({"group": group, "augmentation_percent": count * 100 / 16, "seed": seed,
                             "node_MAE_ps": float(np.abs(p - y).mean()),
                             "node_R2": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)), "nodes": int(len(y))})
        part = [r for r in per_seed if r["group"] == group]
        summary.append({"group": group, "augmentation_percent": count * 100 / 16,
                        "node_MAE_ps_mean": float(np.mean([r["node_MAE_ps"] for r in part])),
                        "node_MAE_ps_seed_SD": float(np.std([r["node_MAE_ps"] for r in part], ddof=1)),
                        "node_R2_mean": float(np.mean([r["node_R2"] for r in part])),
                        "node_R2_seed_SD": float(np.std([r["node_R2"] for r in part], ddof=1))})
    ref = {r["seed"]: r["node_MAE_ps"] for r in per_seed if r["group"] == "real_only"}
    for row in summary:
        mine = {r["seed"]: r["node_MAE_ps"] for r in per_seed if r["group"] == row["group"]}
        row["seeds_better_than_real_only"] = sum(mine[s] < ref[s] for s in SEEDS)
        row["MAE_reduction_vs_real_only_percent"] = 100 * (1 - row["node_MAE_ps_mean"] / np.mean(list(ref.values())))
    write_csv(OUT / "per_seed.csv", per_seed)
    write_csv(OUT / "summary.csv", summary)
    status("complete")
    print(json.dumps(summary, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("label", "fit", "evaluate", "run"))
    p.add_argument("--workers", type=int, default=48)
    args = p.parse_args()
    if args.command in ("label", "run"):
        label_all(args.workers)
    if args.command in ("fit", "run"):
        fit_all(args.workers)
    if args.command in ("evaluate", "run"):
        evaluate()


if __name__ == "__main__":
    main()
