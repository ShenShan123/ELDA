#!/usr/bin/env python3
"""Fixed five-way augmentation comparison; evaluates test after all fitting."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl, load_specs


def ranks(x):
    order = np.argsort(x, kind="stable")
    result = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        result[order[i:j]] = (i + j - 1) / 2
        i = j
    return result


def metrics(y, pred, families):
    err = np.abs(y - pred)
    fm = [float(err[np.asarray(families) == f].mean()) for f in sorted(set(families))]
    denom = np.sum((y - y.mean()) ** 2)
    ry, rp = ranks(y), ranks(pred)
    return {"MAE_ns": float(err.mean()), "family_macro_MAE_ns": float(np.mean(fm)),
            "RMSE_ns": float(np.sqrt(np.mean((y - pred) ** 2))),
            "R2": float(1 - np.sum((y - pred) ** 2) / denom) if denom else None,
            "Spearman": float(np.corrcoef(ry, rp)[0, 1]) if np.std(rp) and np.std(ry) else None}


class Predictor(nn.Module):
    def __init__(self, cells, pins, hidden, layers):
        super().__init__()
        self.cell = nn.Embedding(cells, hidden)
        self.pin = nn.Embedding(pins, 16)
        self.numeric = nn.Linear(8, hidden)
        self.edge = nn.ModuleList(nn.Linear(32, hidden) for _ in range(layers))
        self.forward_msg = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.reverse_msg = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.self_msg = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(3 * hidden + 8, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, batch):
        types, features, edges, pins, membership, glob, counts = batch
        h = self.cell(types) + self.numeric(features)
        src, dst = edges
        edge = torch.cat((self.pin(pins[0]), self.pin(pins[1])), dim=1)
        fin = torch.bincount(dst, minlength=len(h)).clamp(min=1).unsqueeze(1)
        fout = torch.bincount(src, minlength=len(h)).clamp(min=1).unsqueeze(1)
        for se, fw, rv, norm, edge_proj in zip(self.self_msg, self.forward_msg, self.reverse_msg, self.norms, self.edge):
            ep = edge_proj(edge)
            forward, reverse = torch.zeros_like(h), torch.zeros_like(h)
            forward.index_add_(0, dst, torch.relu(fw(h[src]) + ep))
            reverse.index_add_(0, src, torch.relu(rv(h[dst]) + ep))
            h = torch.relu(norm(se(h) + forward / fin + reverse / fout))
        total = h.new_zeros((len(counts), h.shape[1])).index_add_(0, membership, h)
        average = total / counts.unsqueeze(1)
        maximum = h.new_full((len(counts), h.shape[1]), -float("inf"))
        maximum.scatter_reduce_(0, membership[:, None].expand_as(h), h, reduce="amax", include_self=True)
        pooled = torch.cat((average, maximum, total / counts.sqrt().unsqueeze(1), glob), dim=1)
        return self.head(pooled).squeeze(1)


def pack(items, xmean, xstd, gmean, gstd):
    types, nums, edges, pins, group = [], [], [], [], []
    offset = 0
    for i, item in enumerate(items):
        n = len(item["types"])
        types.append(item["types"])
        nums.append((item["numeric"] - xmean) / xstd)
        edges.append(item["edges"] + offset)
        pins.append(item["pins"])
        group.append(torch.full((n,), i, dtype=torch.long))
        offset += n
    return (torch.cat(types), torch.cat(nums), torch.cat(edges, dim=1), torch.cat(pins, dim=1), torch.cat(group),
            (torch.stack([item["globals"] for item in items]) - gmean) / gstd,
            torch.tensor([len(item["types"]) for item in items], dtype=torch.float32))


@torch.no_grad()
def predict(model, items, scalers, ymean, ystd):
    model.eval()
    result = []
    for i in range(0, len(items), 32):
        result.extend((model(pack(items[i:i + 32], *scalers)) * ystd + ymean).tolist())
    return np.asarray(result)


def fit_gnn(base, aug, validation, config, ncell, npin, seed, output, max_steps=None):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.cat([r["numeric"] for r in base])
    g = torch.stack([r["globals"] for r in base])
    scalers = (x.mean(0), x.std(0, unbiased=False).clamp(min=.1), g.mean(0), g.std(0, unbiased=False).clamp(min=.1))
    ymean = float(np.mean([r["y"] for r in base]))
    ystd = max(float(np.std([r["y"] for r in base])), .01)
    model = Predictor(ncell, npin, config["hidden"], config["layers"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    validation_y = np.asarray([r["y"] for r in validation])
    best, best_step, best_state, trace = float("inf"), 0, None, []
    begin = time.monotonic()
    steps = max_steps or config["max_steps"]
    for step in range(1, steps + 1):
        model.train()
        nbase = config["batch_size"] if not aug else config["batch_size"] // 2
        chosen = rng.choices(base, k=nbase)
        if aug:
            chosen += rng.choices(aug, k=config["batch_size"] - nbase)
        pred = model(pack(chosen, *scalers))
        target = torch.tensor([(r["y"] - ymean) / ystd for r in chosen])
        loss = torch.nn.functional.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % config["validation_interval"] == 0 or step == steps:
            vp = predict(model, validation, scalers, ymean, ystd)
            mae = float(np.abs(vp - validation_y).mean())
            trace.append({"step": step, "validation_MAE_ns": mae, "elapsed": time.monotonic() - begin})
            if mae < best:
                best, best_step = mae, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "scalers": scalers, "ymean": ymean, "ystd": ystd, "best_step": best_step,
                "config": config, "seed": seed}, output)
    write(output.with_suffix(".trace.json"), trace)
    return model, scalers, ymean, ystd, {"validation_MAE_ns": best, "selected_step": best_step,
            "training_seconds": time.monotonic() - begin, "parameter_count": sum(p.numel() for p in model.parameters())}


def fit_ridge(base, aug):
    xb = np.stack([r["simple"] for r in base])
    mu, sd = xb.mean(0), np.maximum(xb.std(0), .05)
    items = base + aug
    x = (np.stack([r["simple"] for r in items]) - mu) / sd
    x = np.column_stack([x, np.ones(len(x))])
    y = np.asarray([r["y"] for r in items])
    weights = np.ones(len(base)) if not aug else np.r_[np.full(len(base), .5), np.full(len(aug), .5 * len(base) / len(aug))]
    regularizer = np.eye(x.shape[1])
    regularizer[-1, -1] = 0
    coef = np.linalg.solve(x.T @ (x * weights[:, None]) + regularizer, x.T @ (weights * y))
    return lambda rows: np.column_stack([(np.stack([r["simple"] for r in rows]) - mu) / sd, np.ones(len(rows))]) @ coef


def tensors_from_rows(rows, specs):
    cell_names = sorted(specs)
    pin_names = sorted({p for s in specs.values() for p in s["inputs"] + s["outputs"]})
    cell_map, pin_map = {n: i for i, n in enumerate(cell_names)}, {n: i for i, n in enumerate(pin_names)}
    items = []
    for row in rows:
        graph = row["graph"]
        n = len(graph["cell_types"])
        glob = np.asarray(graph["globals"], dtype=np.float32)
        glob[:7] = np.log1p(glob[:7])
        simple = np.r_[glob, [graph["histogram"].get(c, 0) / n for c in cell_names]]
        edges = graph["edges"]
        items.append({"id": row["id"], "source": row["source"], "split": row["split"], "family": row["family"], "y": row["max_arrival_ns"],
                "fingerprint": graph["structure_fingerprint"],
                "types": torch.tensor([cell_map[c] for c in graph["cell_types"]]),
                "numeric": torch.log1p(torch.tensor(graph["node_features"], dtype=torch.float32)),
                "edges": torch.tensor([[e[0], e[1]] for e in edges], dtype=torch.long).reshape(-1, 2).T.contiguous(),
                "pins": torch.tensor([[pin_map[e[2]], pin_map[e[3]]] for e in edges], dtype=torch.long).reshape(-1, 2).T.contiguous(),
                "globals": torch.tensor(glob), "simple": simple})
    return items, cell_names, pin_names


def select_unique_extra(real, base_limit=256, count=256):
    seen = {r["fingerprint"] for r in real[:base_limit]}
    selected = []
    for row in real[base_limit:]:
        if row["fingerprint"] not in seen:
            seen.add(row["fingerprint"])
            selected.append(row)
        if len(selected) == count:
            return selected
    raise ValueError("Insufficient structure-disjoint extra real data")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE / "run_20261025")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    protocol = read(args.root / "dataset/frozen_protocol.json")
    config = protocol["predictor"]
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    rows = load_jsonl(args.root / "dataset/dataset.jsonl")
    specs = load_specs()
    items, cell_names, pin_names = tensors_from_rows(rows, specs)
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    validation = [r for r in items if r["split"] == "val"]
    test = [r for r in items if r["split"] == "test"]
    if len(real) < 512 or not validation or not test:
        raise ValueError("Insufficient labeled real populations")
    out = args.root / ("profile" if args.profile else "training")
    out.mkdir(parents=True, exist_ok=True)
    if args.worker is None or args.worker == 0:
        write(out / "execution_protocol.json", {"protocol": protocol, "dataset_sha256": sha(args.root / "dataset/dataset.jsonl"),
          "torch_version": torch.__version__, "numpy_version": np.__version__, "device": "cpu", "steps_override": args.steps,
          "real_train_n": len(real), "validation_n": len(validation), "test_n": len(test), "test_family_n": len({r["family"] for r in test})})
    if args.profile:
        fit = fit_gnn(real[:64], [], validation, config, len(cell_names), len(pin_names), 0, out / "profile.pt", max_steps=100)
        print(json.dumps(fit[-1]), flush=True)
        return
    pending, result_rows = [], []
    job_index = 0
    for budget in config["real_budgets"]:
        base = real[:budget]
        for group in protocol["controls"]:
            aug = [] if group == "real_only" else select_unique_extra(real) if group == "extra_real" else [r for r in items if r["source"] == group]
            if group != "real_only" and len(aug) != protocol["augmentation"]["count"]:
                raise ValueError(f"Expected equal augmentation N, {group} has {len(aug)}")
            if not args.aggregate_only and (args.worker is None or args.worker == 0):
                ridge = fit_ridge(base, aug)
                pending.append((budget, group, "Ridge", -1, ridge(test), {"training_seconds": None, "parameter_count": len(base[0]["simple"]) + 1}))
            for seed in config["seeds"]:
                owner = job_index % args.workers
                job_index += 1
                if args.aggregate_only or args.worker is not None and owner != args.worker:
                    continue
                checkpoint = out / f"R{budget}_{group}_seed{seed}.pt"
                model, scales, ym, ys, meta = fit_gnn(base, aug, validation, config, len(cell_names), len(pin_names), seed, checkpoint, args.steps)
                # Predictions are held in memory until all predeclared fits finish.
                pending.append((budget, group, "PinGNN", seed, predict(model, test, scales, ym, ys), meta))
                print(json.dumps({"budget": budget, "group": group, "seed": seed, **meta}), flush=True)
    if args.worker is not None:
        write(out / f"worker_{args.worker}_pending.json", {"test_ids": [r["id"] for r in test],
            "dataset_sha256": sha(args.root / "dataset/dataset.jsonl"), "records": [
            {"budget": b, "group": g, "model": m, "seed": s, "predictions": pred.tolist(), "metadata": meta}
            for b, g, m, s, pred, meta in pending]})
        print(json.dumps({"worker": args.worker, "completed_fits": len(pending)}), flush=True)
        return
    if args.aggregate_only:
        for worker in range(args.workers):
            obj = read(out / f"worker_{worker}_pending.json")
            assert obj["test_ids"] == [r["id"] for r in test]
            assert obj["dataset_sha256"] == sha(args.root / "dataset/dataset.jsonl")
            pending.extend((r["budget"], r["group"], r["model"], r["seed"], np.asarray(r["predictions"]), r["metadata"]) for r in obj["records"])
        assert len(pending) == len(config["real_budgets"]) * len(protocol["controls"]) * (len(config["seeds"]) + 1)
        corrected = out / "extra_real_corrected_pending.json"
        if corrected.exists():
            obj = read(corrected)
            assert obj["test_ids"] == [r["id"] for r in test]
            pending = [row for row in pending if row[1] != "extra_real"]
            pending.extend((r["budget"], "extra_real", r["model"], r["seed"], np.asarray(r["predictions"]), r["metadata"]) for r in obj["records"])
    y = np.asarray([r["y"] for r in test])
    families = [r["family"] for r in test]
    with (out / "test_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["real_budget", "group", "model", "seed", "id", "family", "y_ns", "prediction_ns"])
        writer.writeheader()
        for budget, group, model, seed, pred, meta in pending:
            if model == "PinGNN":
                corrected_name = out / f"R{budget}_extra_real_deduplicated_seed{seed}.pt"
                meta["checkpoint_path"] = str(corrected_name if group == "extra_real" and corrected_name.exists() else out / f"R{budget}_{group}_seed{seed}.pt")
            result_rows.append({"real_budget": budget, "group": group, "model": model, "seed": seed, **metrics(y, pred, families), **meta})
            for sample, yp in zip(test, pred):
                writer.writerow({"real_budget": budget, "group": group, "model": model, "seed": seed, "id": sample["id"],
                                 "family": sample["family"], "y_ns": sample["y"], "prediction_ns": float(yp)})
    fields = sorted({k for row in result_rows for k in row})
    with (out / "downstream_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result_rows)
    write(out / "results.json", result_rows)
    print(json.dumps({"results": str(out / "downstream_results.csv"), "rows": len(result_rows)}), flush=True)


if __name__ == "__main__":
    main()
