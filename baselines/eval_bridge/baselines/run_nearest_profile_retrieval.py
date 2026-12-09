#!/usr/bin/env python3
"""Train-only nearest-profile retrieval baseline for GC_FULL partitions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch


DEGREE_BINS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, None))
SCALAR_FIELDS = (
    "node_count",
    "edge_count",
    "cell_count",
    "boundary_count",
    "driver_stub_count",
    "load_stub_count",
    "private_output_count",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--target-count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--net-node-type-id", type=int, default=139)
    parser.add_argument("--boundary-node-type-id", type=int, default=140)
    parser.add_argument("--shortlist-size", type=int, default=512)
    parser.add_argument("--no-reuse", action="store_true")
    parser.add_argument(
        "--no-structural-reuse",
        action="store_true",
        help="Reject candidates whose canonical typed-graph signature was already selected.",
    )
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def safe_int(row: dict[str, str], key: str) -> int:
    try:
        return int(float(row.get(key, 0) or 0))
    except (TypeError, ValueError):
        return 0


def binned_hist(values: np.ndarray) -> np.ndarray:
    hist = np.zeros(len(DEGREE_BINS), dtype=np.float32)
    for idx, (low, high) in enumerate(DEGREE_BINS):
        if high is None:
            hist[idx] = np.count_nonzero(values >= low)
        else:
            hist[idx] = np.count_nonzero((values >= low) & (values <= high))
    total = float(hist.sum())
    return hist / total if total else hist


def scalar_labels(graph: object) -> np.ndarray:
    x = getattr(graph, "x", None)
    if x is None:
        return np.empty(0, dtype=np.int64)
    x = x.detach().cpu()
    if x.ndim == 1:
        return x.numpy().astype(np.int64, copy=False)
    if x.shape[1] == 1:
        return x[:, 0].numpy().astype(np.int64, copy=False)
    # One-hot encoded labels are reduced to their categorical IDs.
    return x.argmax(dim=1).numpy().astype(np.int64, copy=False)


def profile_graph(
    row: dict[str, str],
    *,
    max_node_type: int,
    net_node_type_id: int,
    boundary_node_type_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    graph = torch.load(row["path"], map_location="cpu", weights_only=False)
    node_count = int(graph.num_nodes)
    edge_index = graph.edge_index.detach().cpu().to(torch.long)
    edge_count = int(edge_index.shape[1])
    labels = scalar_labels(graph)

    excluded = np.isin(labels, [net_node_type_id, boundary_node_type_id])
    cell_labels = labels[~excluded]
    cell_hist = np.bincount(cell_labels, minlength=max_node_type + 1).astype(np.float32)
    if cell_hist.sum():
        cell_hist /= cell_hist.sum()

    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()
    out_degree = np.bincount(src, minlength=node_count)
    undirected_degree = np.bincount(
        np.concatenate((src, dst)), minlength=node_count
    )
    scalar = np.asarray(
        [
            node_count,
            edge_count,
            int(cell_labels.size),
            int(np.count_nonzero(labels == boundary_node_type_id)),
            safe_int(row, "driver_stub_count"),
            safe_int(row, "load_stub_count"),
            safe_int(row, "private_output_count"),
        ],
        dtype=np.float32,
    )
    return scalar, cell_hist, binned_hist(out_degree), binned_hist(undirected_degree)


def cache_key(dataset_root: Path, split: str, rows: list[dict[str, str]]) -> str:
    payload = f"{dataset_root.resolve()}|{split}|{len(rows)}|nearest-profile-v1"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_or_load_profiles(
    rows: list[dict[str, str]],
    *,
    split: str,
    dataset_root: Path,
    cache_dir: Path,
    max_node_type: int,
    net_node_type_id: int,
    boundary_node_type_id: int,
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{split}_{cache_key(dataset_root, split, rows)}.npz"
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return {key: cached[key] for key in cached.files}

    scalars = []
    cell_hists = []
    out_hists = []
    degree_hists = []
    paths = []
    source_paths = []
    for idx, row in enumerate(rows):
        scalar, cell_hist, out_hist, degree_hist = profile_graph(
            row,
            max_node_type=max_node_type,
            net_node_type_id=net_node_type_id,
            boundary_node_type_id=boundary_node_type_id,
        )
        scalars.append(scalar)
        cell_hists.append(cell_hist)
        out_hists.append(out_hist)
        degree_hists.append(degree_hist)
        paths.append(row["path"])
        source_paths.append(row.get("source_path", ""))
        if (idx + 1) % 5000 == 0:
            print(f"profiled {split}: {idx + 1}/{len(rows)}", flush=True)

    data = {
        "scalars": np.stack(scalars),
        "cell_hists": np.stack(cell_hists),
        "out_hists": np.stack(out_hists),
        "degree_hists": np.stack(degree_hists),
        "paths": np.asarray(paths),
        "source_paths": np.asarray(source_paths),
    }
    np.savez_compressed(cache_path, **data)
    return data


def robust_scale(train_scalars: np.ndarray) -> np.ndarray:
    q25, q75 = np.quantile(train_scalars, [0.25, 0.75], axis=0)
    scale = q75 - q25
    scale[scale < 1.0] = 1.0
    return scale.astype(np.float32)


def tv_distance(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(matrix - vector).sum(axis=1)


def canonical_graph_signature(path: str) -> str:
    graph = torch.load(path, map_location="cpu", weights_only=False)
    edge_index = graph.edge_index.detach().cpu()
    edges = sorted(
        {
            (min(int(u), int(v)), max(int(u), int(v)))
            for u, v in edge_index.t().tolist()
            if int(u) != int(v)
        }
    )
    labels = scalar_labels(graph).tolist()
    payload = {
        "node_count": int(graph.num_nodes),
        "node_types": labels,
        "edges": edges,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def retrieve(
    train: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    *,
    shortlist_size: int,
    no_reuse: bool,
    no_structural_reuse: bool,
) -> tuple[list[int], list[dict[str, float]]]:
    scale = robust_scale(train["scalars"])
    selected: list[int] = []
    diagnostics = []
    used: set[int] = set()
    used_signatures: set[str] = set()
    signature_cache: dict[int, str] = {}

    for target_idx in range(len(targets["paths"])):
        scalar_delta = np.abs(train["scalars"] - targets["scalars"][target_idx]) / scale
        scalar_distance = (
            scalar_delta[:, 0]
            + scalar_delta[:, 1]
            + scalar_delta[:, 2]
            + 0.5 * scalar_delta[:, 3:].sum(axis=1)
        )
        shortlist_n = min(shortlist_size, len(scalar_distance))
        shortlist = np.argpartition(scalar_distance, shortlist_n - 1)[:shortlist_n]
        distance = (
            scalar_distance[shortlist]
            + 2.0
            * tv_distance(train["cell_hists"][shortlist], targets["cell_hists"][target_idx])
            + 2.0
            * tv_distance(train["out_hists"][shortlist], targets["out_hists"][target_idx])
            + tv_distance(
                train["degree_hists"][shortlist], targets["degree_hists"][target_idx]
            )
        )
        order = np.argsort(distance, kind="stable")
        candidate = None
        candidate_pos = None
        for pos in order:
            idx = int(shortlist[pos])
            if no_reuse and idx in used:
                continue
            if no_structural_reuse:
                signature = signature_cache.get(idx)
                if signature is None:
                    signature = canonical_graph_signature(str(train["paths"][idx]))
                    signature_cache[idx] = signature
                if signature in used_signatures:
                    continue
            candidate = idx
            candidate_pos = int(pos)
            break
        if candidate is None:
            raise RuntimeError("no unused retrieval candidate remains")
        selected.append(candidate)
        used.add(candidate)
        if no_structural_reuse:
            used_signatures.add(signature_cache[candidate])
        diagnostics.append(
            {
                "distance": float(distance[candidate_pos]),
                "scalar_distance": float(scalar_distance[candidate]),
                "cell_hist_tv": float(
                    tv_distance(
                        train["cell_hists"][candidate : candidate + 1],
                        targets["cell_hists"][target_idx],
                    )[0]
                ),
                "out_degree_hist_tv": float(
                    tv_distance(
                        train["out_hists"][candidate : candidate + 1],
                        targets["out_hists"][target_idx],
                    )[0]
                ),
                "degree_hist_tv": float(
                    tv_distance(
                        train["degree_hists"][candidate : candidate + 1],
                        targets["degree_hists"][target_idx],
                    )[0]
                ),
            }
        )
    return selected, diagnostics


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    graph_dir = output_dir / "retrieved_graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    for stale in graph_dir.iterdir():
        if stale.is_symlink():
            stale.unlink()

    rows = read_manifest(dataset_root / "full_manifest.csv")
    train_rows = [row for row in rows if row.get("split") == "train"]
    test_rows = [row for row in rows if row.get("split") == "test"]
    rng = random.Random(args.seed)
    rng.shuffle(test_rows)
    target_rows = test_rows[: args.target_count]
    if len(target_rows) != args.target_count:
        raise RuntimeError(f"requested {args.target_count} targets, found {len(target_rows)}")

    max_node_type = max(args.net_node_type_id, args.boundary_node_type_id)
    train = build_or_load_profiles(
        train_rows,
        split="train",
        dataset_root=dataset_root,
        cache_dir=Path(args.cache_dir),
        max_node_type=max_node_type,
        net_node_type_id=args.net_node_type_id,
        boundary_node_type_id=args.boundary_node_type_id,
    )
    targets = build_or_load_profiles(
        target_rows,
        split=f"test_seed{args.seed}_n{args.target_count}",
        dataset_root=dataset_root,
        cache_dir=Path(args.cache_dir),
        max_node_type=max_node_type,
        net_node_type_id=args.net_node_type_id,
        boundary_node_type_id=args.boundary_node_type_id,
    )
    selected, diagnostics = retrieve(
        train,
        targets,
        shortlist_size=args.shortlist_size,
        no_reuse=args.no_reuse or args.no_structural_reuse,
        no_structural_reuse=args.no_structural_reuse,
    )

    records = []
    selected_paths = []
    for target_idx, (train_idx, diagnostic) in enumerate(zip(selected, diagnostics)):
        source = Path(str(train["paths"][train_idx]))
        link = graph_dir / f"retrieval_{target_idx:05d}.pt"
        link.symlink_to(source)
        selected_paths.append(str(source))
        records.append(
            {
                "sample_id": target_idx,
                "target_test_path": str(targets["paths"][target_idx]),
                "target_source_path": str(targets["source_paths"][target_idx]),
                "retrieved_train_path": str(source),
                "retrieved_source_path": str(train["source_paths"][train_idx]),
                "artifact_path": str(link),
                **diagnostic,
            }
        )

    train_path_set = {row["path"] for row in train_rows}
    test_path_set = {row["path"] for row in test_rows}
    selected_counter = Counter(selected_paths)
    target_paths = {str(path) for path in targets["paths"]}
    target_sources = {str(path) for path in targets["source_paths"] if str(path)}
    selected_sources = {
        str(train["source_paths"][idx]) for idx in selected if str(train["source_paths"][idx])
    }
    audit = {
        "method_name": "Nearest-Profile-Retrieval",
        "candidate_pool_split": "train",
        "target_split": "test",
        "seed": args.seed,
        "target_count": args.target_count,
        "train_pool_count": len(train_rows),
        "selected_count": len(selected),
        "selected_unique_path_count": len(selected_counter),
        "selected_path_reuse_count": len(selected) - len(selected_counter),
        "selected_unique_ratio": len(selected_counter) / len(selected),
        "no_reuse_mode": args.no_reuse,
        "no_structural_reuse_mode": args.no_structural_reuse,
        "selected_path_outside_train_count": sum(path not in train_path_set for path in selected_paths),
        "selected_path_in_test_manifest_count": sum(path in test_path_set for path in selected_paths),
        "selected_path_equals_target_count": sum(path in target_paths for path in selected_paths),
        "source_path_overlap_with_targets_count": len(selected_sources & target_sources),
        "distance_definition": {
            "scalar": "robust-IQR normalized L1 over node/edge/cell/boundary/profile counts",
            "cell_type_histogram": "2 * total variation",
            "out_degree_fanout_histogram": "2 * total variation",
            "degree_histogram": "1 * total variation",
            "shortlist_size": args.shortlist_size,
        },
        "profile_fields": list(SCALAR_FIELDS),
        "mean_distance": float(np.mean([item["distance"] for item in diagnostics])),
        "mean_cell_hist_tv": float(
            np.mean([item["cell_hist_tv"] for item in diagnostics])
        ),
        "mean_out_degree_hist_tv": float(
            np.mean([item["out_degree_hist_tv"] for item in diagnostics])
        ),
        "mean_degree_hist_tv": float(
            np.mean([item["degree_hist_tv"] for item in diagnostics])
        ),
        "generation_capability": False,
        "novel_generation_claimed": False,
        "repair_used": False,
        "retry_used": False,
        "all_attempts_kept": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval_records.json").write_text(json.dumps(records, indent=2) + "\n")
    (output_dir / "retrieval_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
