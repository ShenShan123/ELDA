#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path("/path/to/eda_synthesis_baselines")
OUT = ROOT / "reports/final_baseline/phase10_6_main_graph_quality_table"
CSV_PATH = OUT / "table_main_graph_quality_vun.csv"
MD_PATH = OUT / "table_main_graph_quality_vun.md"
REPORT_PATH = OUT / "density_mmd_main_table_report.json"
METHOD_ALIASES = {
    "Nearest-Profile-Retrieval structural unique": "Nearest-Profile-Retrieval",
}
H_RATIO_COL = "ĥ(A²,Y) ratio →1"
CLEAN_FIELDNAMES = [
    "Method",
    "Graph valid ↑",
    "Unique ↑",
    "Novelty ↑",
    "V.U.N. ↑",
    H_RATIO_COL,
    "Density MMD ↓",
    "Degree MMD ↓",
    "Out-degree W1 ↓",
    "Norm. Components W1 ↓",
    "LCC W1 ↓",
]
DEGREE_MMD_RECOVERY = {
    "AutoGraph-labeled-llama-s-e20-best": "0.058133",
    "G2PT-labeled-e25-best": "0.073620",
    "DiGress-full": "0.334204",
    "Nearest-Profile-Retrieval structural unique": "0.001265",
    "Source-Net V6.1 best7epoch topology-safe": "0.048549",
}

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from compute_supplemental_graph_mmd_metrics import (  # noqa: E402
    gaussian_mmd2,
    load_graph,
    method_paths,
)


def edge_density_vector(graph: dict) -> np.ndarray:
    n = int(graph["num_nodes"])
    e = len(graph["edges"])
    density = (2.0 * e / (n * (n - 1))) if n > 1 else 0.0
    return np.asarray([density], dtype=np.float64)


def load_density_features(paths: list[Path]) -> tuple[list[np.ndarray], int]:
    features: list[np.ndarray] = []
    failures = 0
    for path in paths:
        graph = load_graph(path)
        if graph is None:
            failures += 1
            continue
        features.append(edge_density_vector(graph))
    return features, failures


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{float(value):.6f}"


def render_markdown(rows: list[dict[str, str]]) -> str:
    fields = list(rows[0].keys()) if rows else []
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" if index == 0 else "---:" for index, _ in enumerate(fields)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join("" if row.get(field) is None else str(row.get(field, "")) for field in fields) + " |")

    existing = MD_PATH.read_text(encoding="utf-8")
    notes_index = existing.find("\nNotes:\n")
    notes = existing[notes_index + 1 :] if notes_index >= 0 else ""
    if "Density MMD" not in notes:
        notes = notes.replace(
            "- ĥ(A²,Y) follows",
            "- Density MMD is a 1D Gaussian-kernel MMD² over edge-density samples, computed against the same reference view as the original density column.\n"
            "- ĥ(A²,Y) follows",
        )
    return "\n".join(lines) + "\n\n" + notes


def read_main_rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty table: {CSV_PATH}")
    if "ĥ(A²" not in rows[0]:
        return [{field: row.get(field, "") for field in CLEAN_FIELDNAMES} for row in rows]

    repaired = []
    for row in rows:
        method = row["Method"]
        repaired.append(
            {
                "Method": method,
                "Graph valid ↑": row.get("Graph valid ↑", ""),
                "Unique ↑": row.get("Unique ↑", ""),
                "Novelty ↑": row.get("Novelty ↑", ""),
                "V.U.N. ↑": row.get("V.U.N. ↑", ""),
                H_RATIO_COL: row.get("ĥ(A²", ""),
                "Density MMD ↓": row.get("Density MMD ↓", ""),
                "Degree MMD ↓": DEGREE_MMD_RECOVERY.get(method, row.get("Degree MMD ↓", "")),
                "Out-degree W1 ↓": row.get("Degree MMD ↓", ""),
                "Norm. Components W1 ↓": row.get("Out-degree W1 ↓", ""),
                "LCC W1 ↓": row.get("Norm. Components W1 ↓", ""),
            }
        )
    return repaired


def main() -> None:
    paths_by_method = method_paths()
    ref_gc, _ = load_density_features(paths_by_method["Reference-GC_FULL-test"][0])
    ref_v61, _ = load_density_features(paths_by_method["Reference-V6.1-clean-oracle"][0])

    density_mmd: dict[str, dict[str, object]] = {}
    for method, (paths, role) in paths_by_method.items():
        if method.startswith("Reference-"):
            continue
        generated, failures = load_density_features(paths)
        ref = ref_v61 if method.startswith("Source-Net V6.1") else ref_gc
        value = gaussian_mmd2(ref, generated)
        density_mmd[method] = {
            "density_MMD": value,
            "generated_artifact_count": len(paths),
            "generated_loaded_count": len(generated),
            "generated_load_failures": failures,
            "reference_loaded_count": len(ref),
            "reference_set": "V6.1 clean oracle projection" if method.startswith("Source-Net V6.1") else "GC_FULL test split",
            "role": role,
        }

    rows = read_main_rows()
    old_col = "Density W1 ↓"
    new_col = "Density MMD ↓"
    fieldnames = list(CLEAN_FIELDNAMES)

    updated_rows: list[dict[str, str]] = []
    for row in rows:
        method = row["Method"]
        metric_method = METHOD_ALIASES.get(method, method)
        updated = {field: row.get(field, "") for field in row.keys()}
        if old_col in updated:
            updated.pop(old_col)
        if metric_method not in density_mmd:
            raise RuntimeError(f"missing Density MMD for table method {method!r}")
        updated[new_col] = format_float(density_mmd[metric_method]["density_MMD"])
        reordered = {field: updated.get(field, "") for field in fieldnames}
        updated_rows.append(reordered)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)

    MD_PATH.write_text(render_markdown(updated_rows), encoding="utf-8")
    REPORT_PATH.write_text(
        json.dumps(
            {
                "metric": "Density MMD",
                "definition": "1D Gaussian-kernel MMD^2 over per-graph edge-density values. Generic baselines use the GC_FULL test split reference; Source-Net V6.1 uses the V6.1 clean oracle projected reference.",
                "methods": density_mmd,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(density_mmd, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
