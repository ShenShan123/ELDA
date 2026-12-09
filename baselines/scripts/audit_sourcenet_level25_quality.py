#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def distribution(values: list[float]) -> dict:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "p05": percentile(values, 0.05),
        "p25": percentile(values, 0.25),
        "median": percentile(values, 0.50),
        "p75": percentile(values, 0.75),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values) if values else None,
        "mean": mean(values) if values else None,
        "zero_count": sum(float(v) == 0.0 for v in values),
        "zero_rate": (sum(float(v) == 0.0 for v in values) / len(values)) if values else None,
    }


def token_value(record: list[str], key: str) -> str:
    try:
        return str(record[record.index(key) + 1])
    except (ValueError, IndexError):
        return "UNKNOWN"


def source_kind_fanout(attempt_dir: Path) -> Counter:
    payload = load_json(attempt_dir / "source_net_records.json")
    out: Counter = Counter()
    for record in payload.get("records", []):
        kind = token_value(record, "SOURCE_KIND")
        bucket = token_value(record, "FANOUT_BUCKET")
        out[(kind, bucket)] += 1
    return out


def reused_cell_ids(attempt_dir: Path) -> set[int]:
    path = attempt_dir / "export" / "fallback_events.jsonl"
    ids: set[int] = set()
    if not path.exists():
        return ids
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("fallback_kind") == "reused_input" and event.get("gate_id") is not None:
            ids.add(int(event["gate_id"]))
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Level-2.5 quality audit for existing Source-Net attempts.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "level25_quality_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    source_hist: Counter = Counter()
    exact_fanout_hist: Counter = Counter()
    missing_artifacts: list[dict] = []

    for attempt_dir in sorted((run_dir / "attempts").glob("attempt_*")):
        strict_path = attempt_dir / "strict_export_report.json"
        yosys_path = attempt_dir / "yosys_report.json"
        if not strict_path.exists() or not yosys_path.exists():
            missing_artifacts.append({
                "attempt": attempt_dir.name,
                "missing_strict": not strict_path.exists(),
                "missing_yosys": not yosys_path.exists(),
            })
            continue

        strict = load_json(strict_path)
        yosys = load_json(yosys_path)
        export = strict.get("export", {})
        issues = export.get("issue_counter", {})
        netlist = export.get("quality_metrics", {}).get("netlist", {})
        legalization = export.get("export_stats", {}).get("practical_legalization", {})
        fanout_hist = netlist.get("fanout_histogram", {})
        for fanout, count in fanout_hist.items():
            exact_fanout_hist[int(fanout)] += int(count)
        source_hist.update(source_kind_fanout(attempt_dir))

        cell_count = int(export.get("cell_count", 0) or 0)
        reused_cells = reused_cell_ids(attempt_dir)
        fallback_count = int(export.get("fallback_event_count", 0) or 0)
        reused_inputs = int(netlist.get("reused_inputs", export.get("reused_inputs", 0)) or 0)
        deterministic_splits = int(netlist.get("multi_driver_splits", issues.get("multi_driver_splits", 0)) or 0)
        same_net_reuse_reduced = int(legalization.get("same_net_reuse_reduced", 0) or 0)
        topology_ratio = float(netlist.get("topology_repair_free_ratio", 0.0) or 0.0)
        max_fanout = max((int(k) for k, v in fanout_hist.items() if int(v) > 0), default=0)
        missing_before = int(netlist.get(
            "missing_required_input_before_pool",
            issues.get("missing_required_input_before_pool", 0),
        ) or 0)
        strict_pass = bool(strict.get("strict_export_pass", False))
        yosys_pass = bool(
            yosys.get("yosys_read_verilog_pass", False)
            and yosys.get("yosys_check_pass", False)
            and yosys.get("yosys_synth_pass", False)
        )
        repair_free = bool(
            reused_inputs == 0
            and fallback_count == 0
            and deterministic_splits == 0
            and same_net_reuse_reduced == 0
            and missing_before == 0
            and math.isclose(topology_ratio, 1.0, abs_tol=1e-12)
        )
        rows.append({
            "attempt": attempt_dir.name,
            "cell_count": cell_count,
            "reused_inputs": reused_inputs,
            "cells_with_reused_inputs": len(reused_cells),
            "cells_with_reused_inputs_ratio": (len(reused_cells) / cell_count) if cell_count else None,
            "fallback_event_count": fallback_count,
            "topology_repair_free_ratio": topology_ratio,
            "max_fanout": max_fanout,
            "missing_input_before_export": missing_before,
            "synthetic_split_count": deterministic_splits,
            "same_net_reuse_reduced": same_net_reuse_reduced,
            "strict_pass": strict_pass,
            "yosys_valid": yosys_pass,
            "repair_free": repair_free,
        })

    def vals(key: str) -> list[float]:
        return [float(row[key]) for row in rows if row.get(key) is not None]

    pooled_fanouts: list[float] = []
    for fanout, count in exact_fanout_hist.items():
        pooled_fanouts.extend([float(fanout)] * int(count))
    nonzero_pooled_fanouts = [value for value in pooled_fanouts if value > 0]

    source_hist_nested: dict[str, dict[str, int]] = defaultdict(dict)
    for (kind, bucket), count in sorted(source_hist.items()):
        source_hist_nested[kind][bucket] = int(count)

    sample_count = len(rows)
    summary = {
        "audit_name": "Source-Net Level-2.5 existing-candidate quality audit",
        "run_dir": str(run_dir),
        "sample_count": sample_count,
        "missing_artifact_count": len(missing_artifacts),
        "metric_definitions": {
            "synthetic_split_count": "multi_driver_splits/deterministic splits only",
            "same_net_reuse_reduced": "same-net input reuse replaced during final Verilog legalization; reported separately",
            "p95_fanout": "p95 over all exported nets pooled across attempts",
            "max_fanout": "per-attempt maximum exported-net fanout",
            "cells_with_reused_inputs_ratio": "unique cells with reused_input fallback divided by exported cell count",
            "repair_free": "no reused inputs, fallback events, deterministic splits, same-net legalization replacements, or missing inputs, and topology_repair_free_ratio=1",
        },
        "distributions": {
            key: distribution(vals(key))
            for key in (
                "reused_inputs",
                "fallback_event_count",
                "topology_repair_free_ratio",
                "max_fanout",
                "cells_with_reused_inputs_ratio",
                "missing_input_before_export",
                "synthetic_split_count",
                "same_net_reuse_reduced",
            )
        },
        "pooled_exported_net_fanout": {
            "distribution": distribution(pooled_fanouts),
            "all_nets_p95_fanout": percentile(pooled_fanouts, 0.95),
            "nonzero_fanout_nets_distribution": distribution(nonzero_pooled_fanouts),
            "nonzero_nets_p95_fanout": percentile(nonzero_pooled_fanouts, 0.95),
            "per_attempt_max_fanout_p95": distribution(vals("max_fanout"))["p95"],
            "histogram": {str(k): int(v) for k, v in sorted(exact_fanout_hist.items())},
        },
        "source_kind_fanout_bucket_histogram": dict(source_hist_nested),
        "rates": {
            "attempts_with_reused_inputs": sum(row["reused_inputs"] > 0 for row in rows) / sample_count if sample_count else None,
            "attempts_with_fallback_events": sum(row["fallback_event_count"] > 0 for row in rows) / sample_count if sample_count else None,
            "attempts_with_max_fanout_gt_32": sum(row["max_fanout"] > 32 for row in rows) / sample_count if sample_count else None,
            "attempts_with_max_fanout_gt_64": sum(row["max_fanout"] > 64 for row in rows) / sample_count if sample_count else None,
            "repair_free_rate": sum(row["repair_free"] for row in rows) / sample_count if sample_count else None,
            "strict_pass_rate": sum(row["strict_pass"] for row in rows) / sample_count if sample_count else None,
            "yosys_valid_rate": sum(row["yosys_valid"] for row in rows) / sample_count if sample_count else None,
        },
        "failure_counts": {
            "reused_inputs_nonzero": sum(row["reused_inputs"] > 0 for row in rows),
            "fallback_event_count_nonzero": sum(row["fallback_event_count"] > 0 for row in rows),
            "topology_repair_free_ratio_below_1": sum(row["topology_repair_free_ratio"] < 1 for row in rows),
            "missing_input_before_export_nonzero": sum(row["missing_input_before_export"] > 0 for row in rows),
            "synthetic_split_count_nonzero": sum(row["synthetic_split_count"] > 0 for row in rows),
            "same_net_reuse_reduced_nonzero": sum(row["same_net_reuse_reduced"] > 0 for row in rows),
            "strict_fail": sum(not row["strict_pass"] for row in rows),
            "yosys_invalid": sum(not row["yosys_valid"] for row in rows),
        },
        "missing_artifacts": missing_artifacts,
    }

    csv_path = output_dir / "level25_attempt_quality.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["attempt"])
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "level25_quality_breakdown.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    d = summary["distributions"]
    r = summary["rates"]
    lines = [
        "# Source-Net Level-2.5 Quality Audit",
        "",
        f"- Attempts audited: `{sample_count}`",
        f"- Strict pass rate: `{r['strict_pass_rate']:.6f}`",
        f"- Yosys valid rate: `{r['yosys_valid_rate']:.6f}`",
        f"- Repair-free rate: `{r['repair_free_rate']:.6f}`",
        f"- Attempts with reused inputs: `{r['attempts_with_reused_inputs']:.6f}`",
        f"- Attempts with fallback events: `{r['attempts_with_fallback_events']:.6f}`",
        f"- All exported-net fanout p95: `{summary['pooled_exported_net_fanout']['all_nets_p95_fanout']}`",
        f"- Nonzero exported-net fanout p95: `{summary['pooled_exported_net_fanout']['nonzero_nets_p95_fanout']}`",
        f"- Per-attempt maximum fanout p95: `{summary['pooled_exported_net_fanout']['per_attempt_max_fanout_p95']}`",
        "",
        "| Metric | Mean | Median | P95 | Max | Zero rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in (
        "reused_inputs",
        "fallback_event_count",
        "topology_repair_free_ratio",
        "max_fanout",
        "cells_with_reused_inputs_ratio",
        "missing_input_before_export",
        "synthetic_split_count",
        "same_net_reuse_reduced",
    ):
        item = d[key]
        lines.append(
            f"| {key} | {item['mean']:.6g} | {item['median']:.6g} | "
            f"{item['p95']:.6g} | {item['max']:.6g} | {item['zero_rate']:.6g} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "A strict/Yosys pass is a syntax and single-driver legality result. It is not equivalent to repair-free topology.",
        "Use reused-input prevalence, topology repair-free ratio, and high-fanout prevalence to prioritize Level-3 constraints.",
        "",
    ])
    (output_dir / "level25_quality_breakdown.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
