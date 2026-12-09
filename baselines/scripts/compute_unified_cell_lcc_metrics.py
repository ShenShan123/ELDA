#!/usr/bin/env python3
"""Recompute main-table and assembly LCC metrics on one cell-only view.

The canonical connectivity view contains standard-cell instances only.  For
each explicit net/source/boundary node, all incident cells are unioned.  Direct
cell-to-cell edges are unioned directly.  Direction, reciprocal edges,
parallel incidences, self loops, and the number of explicit net nodes do not
change connected components.
"""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
DATASET = Path(
    "/path/to/elda_data/"
    "CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD"
)
MAIN_OUT = (
    ROOT
    / "reports/final_baseline/phase10_8_endpoint_fidelity_main_table"
    / "unified_cell_lcc"
)
NATIVE_REFERENCE_CACHE = (
    ROOT
    / "reports/final_baseline/phase10_8_endpoint_fidelity_main_table/"
    "native_v61_reference_rows_dedup11390.jsonl"
)
ASSEMBLY_ROOT = (
    ROOT
    / "results/source_net_v61/full_design_stitch/"
    "random100_medium_n1900_3500_strict_20260724"
)
OUT = (
    ROOT
    / "reports/final_baseline/unified_cell_lcc_20260729"
)
CONNECTOR_TYPES = frozenset({-1, 139, 140})
BOOTSTRAP_SEED = 20260729
BOOTSTRAP_RESAMPLES = 10_000

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from compute_unified_dedup11390_reference_metrics import (  # noqa: E402
    dedup_reference_paths,
    load_graph,
    method_paths,
    wasserstein_1d,
)


ELDA_METHODS = {
    "Frequency sampler": (
        ROOT
        / "results/source_net_v61/d2_policy_main_n1024/"
        "field_frequency/attempts"
    ),
    "ELDA_Unconstrained": (
        ROOT
        / "results/source_net_v61/d2_policy_main_n1024/"
        "unconstrained_lm/attempts"
    ),
    "ELDA_Syntax": (
        ROOT
        / "results/source_net_v61/d2_policy_main_n1024/"
        "syntax_only_lm/attempts"
    ),
    "ELDA": (
        ROOT
        / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/"
        "attempts"
    ),
}

ASSEMBLY_METHODS = {
    "AutoGraph-labeled": (
        "common_k1024/baselines/autograph/"
        "hybrid_repaired_scaffold_all.pt"
    ),
    "G2PT-labeled": (
        "common_k1024/baselines/g2pt/"
        "hybrid_repaired_scaffold_all.pt"
    ),
    "DiGress": (
        "common_k1024/baselines/digress/"
        "hybrid_repaired_scaffold_all.pt"
    ),
    "ELDA": "common_k1024/v61/hybrid_generated_replace_all.pt",
}


class DisjointSet:
    def __init__(self, items: list[int]) -> None:
        self.parent = {item: item for item in items}
        self.size = {item: 1 for item in items}

    def find(self, item: int) -> int:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union(self, left: int, right: int) -> None:
        left = self.find(left)
        right = self.find(right)
        if left == right:
            return
        if self.size[left] < self.size[right]:
            left, right = right, left
        self.parent[right] = left
        self.size[left] += self.size[right]


def cell_lcc_feature(graph: dict[str, Any]) -> dict[str, Any]:
    n = int(graph["node_count"])
    labels = graph.get("labels")
    if labels is None or len(labels) != n:
        raise ValueError("cell-only LCC requires one scalar node type per node")
    cells = [
        index
        for index, label in enumerate(labels)
        if int(label) not in CONNECTOR_TYPES
    ]
    cell_set = set(cells)
    dsu = DisjointSet(cells)
    connector_cells: dict[int, set[int]] = {}
    seen_edges: set[tuple[int, int]] = set()
    for raw_left, raw_right in graph["edges"]:
        left, right = int(raw_left), int(raw_right)
        if (
            left == right
            or not (0 <= left < n and 0 <= right < n)
        ):
            continue
        edge = (min(left, right), max(left, right))
        if edge in seen_edges:
            continue
        seen_edges.add(edge)
        left_cell = left in cell_set
        right_cell = right in cell_set
        if left_cell and right_cell:
            dsu.union(left, right)
        elif left_cell and not right_cell:
            connector_cells.setdefault(right, set()).add(left)
        elif right_cell and not left_cell:
            connector_cells.setdefault(left, set()).add(right)
    for incident in connector_cells.values():
        ordered = sorted(incident)
        if not ordered:
            continue
        anchor = ordered[0]
        for cell in ordered[1:]:
            dsu.union(anchor, cell)
    sizes: dict[int, int] = {}
    for cell in cells:
        root = dsu.find(cell)
        sizes[root] = sizes.get(root, 0) + 1
    cell_count = len(cells)
    return {
        "cell_count": cell_count,
        "cell_component_count": len(sizes),
        "cell_lcc_ratio": (
            max(sizes.values()) / cell_count
            if cell_count
            else None
        ),
        "connector_count": n - cell_count,
    }


def inspect_graph_path(path_text: str) -> dict[str, Any]:
    graph = load_graph(Path(path_text))
    try:
        return {
            "path": path_text,
            **cell_lcc_feature(graph),
            "error": "",
        }
    except ValueError as exc:
        return {
            "path": path_text,
            "cell_lcc_ratio": None,
            "error": str(exc),
        }


def native_object_complete(report: dict[str, Any]) -> bool:
    return bool(
        report.get("token_decode_valid")
        and report.get("section_complete")
        and report.get("EOS_validity")
        and report.get("cell_table_valid")
        and report.get("demand_table_valid")
        and report.get("source_table_valid")
        and report.get("source_load_full_coverage")
        and report.get("demand_exactly_once")
        and int(report.get("source_budget_violation") or 0) == 0
        and int(report.get("same_cell_same_net_reuse") or 0) == 0
    )


def complete_attempt_graphs(root: Path) -> list[str]:
    paths = []
    for attempt in sorted(root.glob("attempt_*")):
        report_path = attempt / "report.json"
        graph_path = attempt / "decoded_graph.pt"
        if not report_path.is_file() or not graph_path.is_file():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if native_object_complete(report):
            paths.append(str(graph_path))
    return paths


def inspect_many(paths: list[str], workers: int = 16) -> list[dict[str, Any]]:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(inspect_graph_path, paths, chunksize=32))


def ratios(rows: list[dict[str, Any]]) -> list[float]:
    return [
        float(row["cell_lcc_ratio"])
        for row in rows
        if row.get("cell_lcc_ratio") is not None
    ]


def paired_bootstrap_w1(
    generated: list[float],
    reference: list[float],
) -> dict[str, Any]:
    left = np.asarray(generated, dtype=np.float64)
    right = np.asarray(reference, dtype=np.float64)
    if left.shape != right.shape or left.size == 0:
        raise ValueError("paired bootstrap requires equally sized nonempty arrays")
    point = float(wasserstein_1d(left.tolist(), right.tolist()))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for index in range(BOOTSTRAP_RESAMPLES):
        selected = rng.integers(0, left.size, size=left.size)
        samples[index] = float(
            wasserstein_1d(
                left[selected].tolist(),
                right[selected].tolist(),
            )
        )
    return {
        "point_estimate": point,
        "bootstrap_sd": float(samples.std(ddof=1)),
        "bootstrap_ci95": [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ],
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_unit": "paired target design",
    }


def compute_main() -> dict[str, Any]:
    reference_paths = dedup_reference_paths()
    generic_reference_rows = inspect_many(reference_paths)
    generic_reference_ratios = ratios(generic_reference_rows)
    native_reference_ratios = []
    for line in NATIVE_REFERENCE_CACHE.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue
        feature = json.loads(line)["feature"]
        native_reference_ratios.append(
            float(
                cell_lcc_feature(
                    {
                        "node_count": feature["node_count"],
                        "labels": feature["labels"],
                        "edges": feature["edges"],
                    }
                )["cell_lcc_ratio"]
            )
        )
    if len(native_reference_ratios) != 11_390:
        raise RuntimeError(
            "expected 11,390 deterministic decoded reference graphs, got "
            f"{len(native_reference_ratios)}"
        )
    methods: dict[str, Any] = {}
    for source_name, (_kind, paths) in method_paths().items():
        display = {
            "AutoGraph-labeled-llama-s-e20-best": "AutoGraph-labeled",
            "G2PT-labeled-e25-best": "G2PT-labeled",
            "DiGress-full": "DiGress-full",
        }[source_name]
        rows = inspect_many(paths, workers=8)
        values = ratios(rows)
        methods[display] = {
            "input_graphs": len(paths),
            "evaluated_graphs": len(values),
            "excluded_graphs": len(paths) - len(values),
            "reference_view": "source-clean graph artifact",
            "cell_lcc_ratio_mean": float(np.mean(values)),
            "cell_lcc_ratio_W1": float(
                wasserstein_1d(values, generic_reference_ratios)
            ),
        }
    for display, root in ELDA_METHODS.items():
        paths = complete_attempt_graphs(root)
        rows = inspect_many(paths, workers=8)
        values = ratios(rows)
        methods[display] = {
            "input_graphs": len(paths),
            "evaluated_graphs": len(values),
            "excluded_graphs": len(paths) - len(values),
            "reference_view": (
                "deterministic ELDA serialization/decode of the same "
                "source-clean reference objects"
            ),
            "cell_lcc_ratio_mean": float(np.mean(values)),
            "cell_lcc_ratio_W1": float(
                wasserstein_1d(values, native_reference_ratios)
            ),
        }
    result = {
        "reference_graphs": len(generic_reference_ratios),
        "generic_reference_cell_lcc_ratio_mean": float(
            np.mean(generic_reference_ratios)
        ),
        "native_decoded_reference_cell_lcc_ratio_mean": float(
            np.mean(native_reference_ratios)
        ),
        "methods": methods,
    }
    MAIN_OUT.mkdir(parents=True, exist_ok=True)
    (MAIN_OUT / "main_cell_lcc_metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def load_pt_as_graph(path: Path) -> dict[str, Any]:
    graph = torch.load(path, map_location="cpu", weights_only=False)
    n = int(getattr(graph, "num_nodes", 0) or 0)
    x = graph.x.detach().cpu()
    if x.dim() == 1:
        labels = [int(value) for value in x.tolist()]
    elif x.dim() == 2 and x.shape[1] == 1:
        labels = [int(value) for value in x[:, 0].tolist()]
    else:
        labels = [int(value) for value in x.argmax(dim=1).tolist()]
    edges = [
        (int(left), int(right))
        for left, right in graph.edge_index.detach().cpu().t().tolist()
    ]
    return {"node_count": n, "labels": labels, "edges": edges}


def compute_assembly() -> dict[str, Any]:
    experiment = json.loads(
        (ASSEMBLY_ROOT / "experiment_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    per_method: dict[str, list[dict[str, Any]]] = {
        method: [] for method in ASSEMBLY_METHODS
    }
    for design in experiment["designs"]:
        manifest_path = Path(design["manifest"])
        manifest = torch.load(
            manifest_path,
            map_location="cpu",
            weights_only=False,
        )
        reference_path = Path(manifest["source_graph_path"])
        reference = cell_lcc_feature(load_pt_as_graph(reference_path))
        design_dir = Path(design["design_dir"])
        for method, relative in ASSEMBLY_METHODS.items():
            assembled_path = design_dir / relative
            assembled = cell_lcc_feature(load_pt_as_graph(assembled_path))
            per_method[method].append(
                {
                    "design_id": design["design_id"],
                    "reference_path": str(reference_path),
                    "assembled_path": str(assembled_path),
                    "reference": reference,
                    "assembled": assembled,
                }
            )
    methods: dict[str, Any] = {}
    for method, rows in per_method.items():
        assembled = [
            float(row["assembled"]["cell_lcc_ratio"])
            for row in rows
        ]
        reference = [
            float(row["reference"]["cell_lcc_ratio"])
            for row in rows
        ]
        methods[method] = {
            "designs": len(rows),
            "assembled_cell_lcc_ratio_mean": float(np.mean(assembled)),
            "reference_cell_lcc_ratio_mean": float(np.mean(reference)),
            "cell_lcc_ratio_W1": paired_bootstrap_w1(
                assembled,
                reference,
            ),
            "rows": rows,
        }
    return {"methods": methods}


def write_outputs(main: dict[str, Any], assembly: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "canonical_cell_connectivity_lcc_v1",
        "interpretation": (
            "sensitivity audit; the projection operator is shared, but "
            "generic graphs and ELDA objects require their respective "
            "equivalent deterministic reference views"
        ),
        "definition": {
            "vertices": "standard-cell instances only",
            "connectivity": (
                "union all cells incident to each explicit net/source/"
                "boundary node; union direct cell-cell edges"
            ),
            "direction": "ignored only for connected components",
            "connector_node_types": sorted(CONNECTOR_TYPES),
            "ratio": "largest cell component / all cell instances",
            "distance": "empirical one-dimensional Wasserstein-1",
        },
        "main_table": main,
        "assembly": assembly,
    }
    (OUT / "unified_cell_lcc_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    main_fields = [
        "Method",
        "Evaluated graphs",
        "Mean cell-LCC ratio",
        "Cell-LCC ratio W1",
    ]
    with (OUT / "main_cell_lcc_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=main_fields)
        writer.writeheader()
        for method, row in main["methods"].items():
            writer.writerow(
                {
                    "Method": method,
                    "Evaluated graphs": row["evaluated_graphs"],
                    "Mean cell-LCC ratio": row[
                        "cell_lcc_ratio_mean"
                    ],
                    "Cell-LCC ratio W1": row[
                        "cell_lcc_ratio_W1"
                    ],
                }
            )
    assembly_fields = [
        "Method",
        "Designs",
        "Mean assembled cell-LCC ratio",
        "Mean reference cell-LCC ratio",
        "Cell-LCC ratio W1",
        "Paired bootstrap SD",
        "Bootstrap CI95 lower",
        "Bootstrap CI95 upper",
    ]
    with (OUT / "assembly_cell_lcc_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=assembly_fields)
        writer.writeheader()
        for method, row in assembly["methods"].items():
            metric = row["cell_lcc_ratio_W1"]
            writer.writerow(
                {
                    "Method": method,
                    "Designs": row["designs"],
                    "Mean assembled cell-LCC ratio": row[
                        "assembled_cell_lcc_ratio_mean"
                    ],
                    "Mean reference cell-LCC ratio": row[
                        "reference_cell_lcc_ratio_mean"
                    ],
                    "Cell-LCC ratio W1": metric["point_estimate"],
                    "Paired bootstrap SD": metric["bootstrap_sd"],
                    "Bootstrap CI95 lower": metric[
                        "bootstrap_ci95"
                    ][0],
                    "Bootstrap CI95 upper": metric[
                        "bootstrap_ci95"
                    ][1],
                }
            )
    lines = [
        "# Unified cell-only LCC audit",
        "",
        "## Main-table population",
        "",
        "| Method | Eval. graphs | Mean cell-LCC ratio | Cell-LCC ratio W1 ↓ |",
        "|---|---:|---:|---:|",
    ]
    for method, row in main["methods"].items():
        lines.append(
            f"| {method} | {row['evaluated_graphs']} | "
            f"{row['cell_lcc_ratio_mean']:.6f} | "
            f"{row['cell_lcc_ratio_W1']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Reference: 11,390 development-deduplicated test "
            "subcircuits. Generic rows use the source-clean graph view "
            f"(mean ratio {main['generic_reference_cell_lcc_ratio_mean']:.6f}); "
            "ELDA-family rows use deterministic ELDA serialization/decode "
            "of the same objects "
            f"(mean ratio "
            f"{main['native_decoded_reference_cell_lcc_ratio_mean']:.6f}).",
            "",
            "## Design-level assembly",
            "",
            "| Method | Designs | Mean assembled ratio | "
            "Mean original ratio | Cell-LCC ratio W1 ↓ | "
            "Paired-bootstrap SD | 95% CI |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method, row in assembly["methods"].items():
        metric = row["cell_lcc_ratio_W1"]
        lines.append(
            f"| {method} | {row['designs']} | "
            f"{row['assembled_cell_lcc_ratio_mean']:.6f} | "
            f"{row['reference_cell_lcc_ratio_mean']:.6f} | "
            f"{metric['point_estimate']:.6f} | "
            f"{metric['bootstrap_sd']:.6f} | "
            f"[{metric['bootstrap_ci95'][0]:.6f}, "
            f"{metric['bootstrap_ci95'][1]:.6f}] |"
        )
    lines.extend(
        [
            "",
            "All values use the same canonical cell-only weak-connectivity "
            "projection operator. Generic graphs and ELDA objects are compared "
            "with their respective equivalent deterministic reference views; "
            "their mean LCC ratios are therefore not cross-view quantities. "
            "Assembly uncertainty is obtained by resampling the 100 matched "
            "original/assembled design pairs.",
        ]
    )
    (OUT / "unified_cell_lcc_metrics.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    main_result = compute_main()
    assembly_result = compute_assembly()
    write_outputs(main_result, assembly_result)
    print(
        json.dumps(
            {
                "output": str(OUT),
                "main": main_result,
                "assembly": {
                    method: {
                        key: value
                        for key, value in row.items()
                        if key != "rows"
                    }
                    for method, row in assembly_result[
                        "methods"
                    ].items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
