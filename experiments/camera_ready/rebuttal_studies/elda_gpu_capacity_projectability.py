"""Explicit typed-projection coverage; never impute missing baseline labels."""
from __future__ import annotations

import csv
from pathlib import Path

from audit_frozen import read, write, write_csv
import elda_p1_capacity_evaluate as evaluation

ORIGINAL_ROWS = evaluation.rows


def coverage():
    entries = ORIGINAL_ROWS(evaluation.RAW / "generated_g2pt_labeled_e25_best.jsonl")[:256]
    rows = []
    for i, r in enumerate(entries):
        feature = r.get("feature") or {}
        labels = feature.get("labels")
        typed = isinstance(labels, list) and len(labels) == feature.get("node_count")
        rows.append({"attempt": i, "path": r.get("path"), "graph_parse_complete": not bool(r.get("error")),
            "typed_projection_possible": not bool(r.get("error")) and typed,
            "reason": r.get("error") or ("" if typed else "Missing cell-type labels in archived output; no imputation/repair")})
    return rows


def typed_rows(path):
    entries = ORIGINAL_ROWS(path)
    if Path(path) == evaluation.RAW / "generated_g2pt_labeled_e25_best.jsonl":
        result = []
        for row in entries:
            f = row.get("feature") or {}
            labels = f.get("labels")
            if not row.get("error") and not (isinstance(labels, list) and len(labels) == f.get("node_count")):
                row = {**row, "error": "Missing labels required by fixed cell projection; retain denominator, no replacement"}
            result.append(row)
        return result
    return entries


def evaluate():
    rows = coverage()
    write_csv(evaluation.OUT / "G2PT_projection_coverage.csv", rows)
    evaluation.rows = typed_rows
    try:
        evaluation.evaluate()
    finally:
        evaluation.rows = ORIGINAL_ROWS
    path = evaluation.OUT / "results.json"
    data = read(path)
    n = data.pop("G2PT_first256_parse_complete")
    assert n == sum(r["typed_projection_possible"] for r in rows)
    data.update(G2PT_first256_typed_projectable=n,
        G2PT_first256_graph_parse_complete=sum(r["graph_parse_complete"] for r in rows),
        projection_coverage_note="Missing labels prevent cell projection. All256 requests retained in coverage; conditional metrics on typed-projectable outputs, equal-n additionally reported. This is not endpoint completeness.")
    for row in data["rows"]:
        row["native_complete_or_typed_projectable"] = row.pop("native_or_graph_parse_complete")
    write(path, data)
    write_csv(evaluation.OUT / "all_metrics.csv", data["rows"])


def audit():
    evaluation.audit()
    rows = coverage()
    recorded = list(csv.DictReader((evaluation.OUT / "G2PT_projection_coverage.csv").open()))
    assert len(recorded) == len(rows) == 256
    assert [r["typed_projection_possible"] == "True" for r in recorded] == [r["typed_projection_possible"] for r in rows]
    result = read(evaluation.OUT / "results.json")
    assert result["G2PT_first256_typed_projectable"] == sum(r["typed_projection_possible"] for r in rows)
    path = evaluation.OUT / "audit.json"
    data = read(path)
    data.update(G2PT_all256_projection_denominators_verified=True,
        G2PT_projection_exclusions_are_missing_labels_not_metric_selection=True)
    write(path, data)
