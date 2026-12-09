#!/usr/bin/env python3
"""Summarize completed final Source-Net V6.1 representation ablations.

This script intentionally skips incomplete variants unless INCLUDE_INCOMPLETE is
set below.  It is safe to rerun after R3 finishes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
SCRIPTS = BASE / "scripts"
sys.path.insert(0, str(AUTOGRAPH))
sys.path.insert(0, str(SCRIPTS))

from autograph.datamodules.data.circuit_source_net_v61_schema import decode_v61  # noqa: E402
import compute_unified_dedup11390_reference_metrics as unified  # noqa: E402
import compute_v61_dedup_reference_sensitivity as native_metrics  # noqa: E402
from recompute_v61_policy_native_metrics import load_or_build_reference  # noqa: E402


REFERENCE = (
    BASE
    / "reports/final_baseline/phase10_8_endpoint_fidelity_main_table"
    / "native_v61_reference_rows_dedup11390.jsonl"
)
OUT = BASE / "results/source_net_v61/final_representation_ablation_parallel/summary_current"
INCLUDE_INCOMPLETE = False

RUNS = {
    "R0 Full V6.1": {
        "removed": "none",
        "root": BASE / "results/source_net_v61/topology_safe_mask_n1024_best7epoch",
        "main_failure": "success",
    },
    "R1 No boundary identity": {
        "removed": "boundary endpoint identity",
        "root": BASE / "results/source_net_v61/final_representation_ablation_parallel/R1/free_run_n1024_final",
        "main_failure": "boundary collapse / token-decode failures",
    },
    "R2 No per-source budget": {
        "removed": "fanout bucket and per-source capacity",
        "root": BASE / "results/source_net_v61/final_representation_ablation_parallel/R2/free_run_n1024_final",
        "main_failure": "budget-free degradation",
    },
    "R3 No full-load assignment": {
        "removed": "SOURCE_LOAD demand pointers",
        "root": BASE / "results/source_net_v61/final_representation_ablation_parallel/R3/free_run_n1024_final_gpu4",
        "main_failure": "missing full-load assignment",
    },
    "R4 Cell-level demand": {
        "removed": "Liberty input-pin identity",
        "root": BASE / "results/source_net_v61/final_representation_ablation_parallel/R4/free_run_n1024_final_gpu3",
        "main_failure": "missing pin identity",
    },
}

FANOUT_BINS = [
    (0, 0, "0"),
    (1, 1, "1"),
    (2, 2, "2"),
    (3, 4, "3-4"),
    (5, 8, "5-8"),
    (9, 16, "9-16"),
    (17, None, "17+"),
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def tv(left: Counter, right: Counter) -> float | None:
    nl, nr = sum(left.values()), sum(right.values())
    if not nl or not nr:
        return None
    return 0.5 * sum(abs(left[k] / nl - right[k] / nr) for k in set(left) | set(right))


def counter_from_jsonable(data: dict[str, Any]) -> Counter:
    out: Counter = Counter()
    for key, value in data.items():
        if isinstance(key, str) and "|" in key:
            parts = tuple(key.split("|", 1))
            out[parts] += int(value)
        else:
            out[key] += int(value)
    return out


def gaussian_mmd2(x: list[np.ndarray], y: list[np.ndarray]) -> float | None:
    if not x or not y:
        return None
    xs = np.stack(x)
    ys = np.stack(y)
    pooled = np.concatenate([xs[: min(len(xs), 256)], ys[: min(len(ys), 256)]], axis=0)
    dists: list[float] = []
    for i in range(min(len(pooled), 256)):
        delta = pooled[i + 1 :] - pooled[i]
        if len(delta):
            dists.extend(np.sum(delta * delta, axis=1).tolist())
    positive = [d for d in dists if d > 0]
    sigma2 = float(np.median(positive)) if positive else 1.0
    if sigma2 <= 0:
        sigma2 = 1.0

    def kernel(a: np.ndarray, b: np.ndarray) -> float:
        total = 0.0
        b_norm = np.sum(b * b, axis=1)
        for i in range(0, len(a), 128):
            aa = a[i : i + 128]
            dist = np.sum(aa * aa, axis=1)[:, None] + b_norm[None, :] - 2.0 * aa.dot(b.T)
            np.maximum(dist, 0.0, out=dist)
            total += float(np.exp(-dist / (2.0 * sigma2)).sum())
        return total

    return kernel(xs, xs) / (len(xs) ** 2) + kernel(ys, ys) / (len(ys) ** 2) - 2.0 * kernel(xs, ys) / (len(xs) * len(ys))


def graph_degrees(graph: Any) -> list[int]:
    degrees = [0] * int(graph.num_nodes)
    for u, v in graph.edge_index.detach().cpu().t().tolist():
        u, v = int(u), int(v)
        if u != v:
            degrees[u] += 1
            degrees[v] += 1
    return degrees


def degree_hist_vector(degrees: list[int], max_degree: int = 256) -> np.ndarray:
    hist = np.zeros(max_degree + 1, dtype=np.float64)
    for degree in degrees:
        hist[min(int(degree), max_degree)] += 1
    return hist / hist.sum() if hist.sum() else hist


def graph_signature(graph: Any) -> str:
    edges = sorted((int(u), int(v)) for u, v in graph.edge_index.detach().cpu().t().tolist())
    labels = graph.x.detach().cpu().reshape(-1).tolist() if getattr(graph, "x", None) is not None else []
    blob = json.dumps({"labels": labels, "edges": edges}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def fanout_bin(value: int) -> str:
    for lo, hi, label in FANOUT_BINS:
        if value >= lo and (hi is None or value <= hi):
            return label
    return "17+"


def source_type(source: dict[str, Any]) -> str:
    kind = str(source.get("source_kind") or "")
    if kind == "BOUNDARY_SOURCE":
        return "boundary_source"
    return "cell_output_source"


def payload_fanouts(payload: dict[str, Any]) -> Counter:
    sources = payload.get("sources") or []
    source_nets = payload.get("source_nets") or []
    source_by_id = {source.get("source_id"): source for source in sources}
    by_source = {source.get("source_id"): 0 for source in sources}
    for source_net in source_nets:
        count = 0
        for chunk in source_net.get("chunks") or []:
            count += len(chunk.get("demand_ids") or [])
        by_source[source_net.get("source_id")] = int(count)
    out: Counter = Counter()
    for source_id, count in by_source.items():
        out[(source_type(source_by_id.get(source_id, {})), fanout_bin(int(count)))] += 1
    return out


def load_tokenizer_from_run_config(root: Path):
    run_config = read_json(root / "run_config.json")
    config = Path(run_config["config"])
    loaded = OmegaConf.load(config)
    cfg = loaded.cfg if "cfg" in loaded else loaded
    datamodule = instantiate(cfg.datamodule)
    datamodule.prepare_data()
    datamodule.setup("fit")
    return datamodule.tokenizer


def reference_rows() -> list[dict[str, Any]]:
    rows = load_or_build_reference()
    if len(rows) != 11390:
        raise RuntimeError(f"unexpected reference size for {REFERENCE}: {len(rows)}")
    return rows


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(bool(row.get(field)) for row in rows) / len(rows) if rows else math.nan


def slugify(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "")
        .replace("/", "_")
    )


def materialize_native_objects(
    name: str, root: Path, reports: list[dict[str, Any]], tokenizer: Any
) -> list[tuple[str, str]]:
    out_dir = OUT / "native_v61_objects" / slugify(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[str, str]] = []
    report_by_attempt = {int(row.get("attempt")): row for row in reports if row.get("attempt") is not None}
    for attempt in sorted((root / "attempts").glob("attempt_*")):
        try:
            index = int(attempt.name.split("_")[-1])
        except Exception:
            continue
        report = report_by_attempt.get(index)
        if not report or not bool(report.get("token_decode_valid")):
            continue
        tokens_path = attempt / "tokens.pt"
        if not tokens_path.exists():
            continue
        graph_target = out_dir / f"{attempt.name}.pt"
        payload_target = out_dir / f"{attempt.name}.payload.json"
        if not graph_target.exists() or not payload_target.exists():
            sequence = torch.load(tokens_path, map_location="cpu", weights_only=False)
            try:
                payload, _ = tokenizer.parse_tokens(sequence)
            except Exception:
                continue
            try:
                graph = tokenizer.decode(sequence)
            except Exception:
                try:
                    graph = decode_v61(
                        payload,
                        net_id=int(tokenizer.net_id),
                        boundary_stub_id=int(tokenizer.boundary_stub_id),
                        cell_to_label=tokenizer.cell_to_label,
                    )
                except Exception:
                    continue
            torch.save(graph, graph_target)
            payload_target.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        pairs.append((str(graph_target), str(payload_target)))
    return pairs


def inspect_projected_graphs(paths: list[str], workers: int = 8) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(unified.inspect_graph_path, paths, chunksize=32):
            rows.append(row)
    return rows


def summarize_variant(name: str, spec: dict[str, Any], ref_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    root = spec["root"]
    reports = [read_json(path) for path in sorted((root / "attempts").glob("attempt_*/report.json"))]
    final = (root / "generation_report.json").exists()
    if not final and not INCLUDE_INCOMPLETE:
        return None

    tokenizer = load_tokenizer_from_run_config(root)
    native_pairs = materialize_native_objects(name, root, reports, tokenizer)
    with ProcessPoolExecutor(max_workers=8) as pool:
        gen_rows = list(pool.map(native_metrics.inspect_generated, native_pairs, chunksize=32))
    dist = native_metrics.summarize(ref_rows, gen_rows, name)

    demand_total = sum(int(row.get("demand_count") or 0) for row in reports)
    same_net_total = sum(int(row.get("same_cell_same_net_reuse") or 0) for row in reports)
    dead_end_count = sum(
        (not bool(row.get("token_decode_valid")))
        or bool(row.get("mask_failure"))
        or bool(row.get("timeout"))
        or (str(row.get("failure_stage") or "") in {"generation_error", "mask_failure", "timeout", "token_decode"})
        for row in reports
    )
    pin_slot_recoverable = sum(
        bool(row.get("demand_table_valid"))
        and row.get("pin_slot_identity_encoded", True) is not False
        for row in reports
    ) / len(reports) if reports else math.nan

    return {
        "variant": name,
        "removed_information": spec["removed"],
        "attempts": len(reports),
        "complete": final,
        "token_valid_rate": rate(reports, "token_decode_valid"),
        "pin_slot_recoverable_rate": pin_slot_recoverable,
        "full_load_recoverable_rate": rate(reports, "source_load_full_coverage"),
        "dead_end_rate": dead_end_count / len(reports) if reports else math.nan,
        "same_net_reuse_per_demand": same_net_total / demand_total if demand_total else 0.0,
        "structural_strict_rate": rate(reports, "strict_pass"),
        "native_verilog_rate": rate(reports, "verify_only_export_pass"),
        "yosys_rate": rate(reports, "yosys_valid"),
        "degree_mmd": dist["degree_MMD"],
        "fanout_tv": dist["fanout_TV"],
        "eval_graphs": len(gen_rows),
        "distribution_view": "native V6.1 decoded graph/payload view",
        "main_failure": spec["main_failure"],
    }


def write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    headers = [
        "Variant",
        "Removed information",
        "Token valid ↑",
        "Pin-slot recoverable ↑",
        "Full-load recoverable ↑",
        "Dead-end ↓",
        "Same-net reuse ↓",
        "Structural strict ↑",
        "Native Verilog ↑",
        "Yosys ↑",
        "Degree MMD ↓",
        "Fanout TV ↓",
        "Eval. graphs",
        "Main failure",
    ]
    lines = [
        "# Source-Net V6.1 final representation ablation current summary",
        "",
        "Scope: completed R variants only; all rates except distribution metrics use all generated attempts as denominator. Distribution metrics use each variant's native decoded graph/payload without repair and report `Eval. graphs`. Reference is the native V6.1 decode of the 11,390 development-deduplicated source-clean test subcircuits.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join([
            row["variant"],
            row["removed_information"],
            fmt(row["token_valid_rate"]),
            fmt(row["pin_slot_recoverable_rate"]),
            fmt(row["full_load_recoverable_rate"]),
            fmt(row["dead_end_rate"]),
            fmt(row["same_net_reuse_per_demand"]),
            fmt(row["structural_strict_rate"]),
            fmt(row["native_verilog_rate"]),
            fmt(row["yosys_rate"]),
            fmt(row["degree_mmd"], 6),
            fmt(row["fanout_tv"]),
            str(row["eval_graphs"]),
            row["main_failure"],
        ]) + " |")
    lines.extend([
        "",
        "Notes:",
        "- Degree MMD uses every token-valid native decoded graph; Fanout TV uses the paired "
        "variant payload and exact `P(source kind, fanout bin)` against the same native reference.",
        "- R1 has only 5 evaluable native graphs, so its distribution metrics are diagnostic and "
        "not statistically comparable to the 1024-sample rows.",
        "- R3 contains no SOURCE_LOAD assignment by construction. Its native fanout audit assigns "
        "zero observed loads to every declared source; no assignment is inferred or repaired.",
        "- R4 retains source-to-demand assignment, so source fanout remains defined, but missing "
        "Liberty input-pin identity makes pin-slot recovery, strict export, and Yosys unavailable.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ref_rows = reference_rows()
    rows = []
    skipped = []
    for name, spec in RUNS.items():
        row = summarize_variant(name, spec, ref_rows)
        if row is None:
            skipped.append(name)
        else:
            rows.append(row)
    (OUT / "representation_ablation_current_summary.json").write_text(
        json.dumps({
            "status": "complete",
            "reference": str(REFERENCE),
            "reference_count": 11390,
            "reference_label": "native V6.1 decode of 11,390 development-deduplicated source-clean test subcircuits",
            "distribution_view": "native V6.1 decoded graph/payload view without repair",
            "skipped_incomplete": skipped,
            "rows": rows,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    with (OUT / "representation_ablation_current_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(rows, OUT / "representation_ablation_current_summary.md")
    print(OUT / "representation_ablation_current_summary.md")


if __name__ == "__main__":
    main()
