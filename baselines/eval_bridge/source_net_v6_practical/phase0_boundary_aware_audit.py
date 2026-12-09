#!/usr/bin/env python3
"""Boundary-aware audit for Source-Net V5 raw/controlled attempts.

Phase 0 goal:
  distinguish source-partition boundary/cut pressure from model-added missing
  required inputs.  This script does not rewrite the serializer, train a model,
  filter attempts, or call recovery outputs "raw".

The audit is intentionally conservative.  It performs endpoint-level comparison
when source/generated dense cell+pin identities line up, and records when the
available artifacts only support count/signature-level evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_ROOT = Path("/path/to/ELDA")
if str(AUTOGRAPH_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH_ROOT))

from tools.v41_sinkfirst_common import build_v41_tokenizer  # noqa: E402


DEFAULT_ATTEMPTS_ROOT = BASE / "results/source_net/controlled_attempts1024_raw_norepair"
DEFAULT_OUT_DIR = BASE / "results/source_net_v6_practical/phase0_boundary_audit"
DEFAULT_V41_ROOT = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V4_1_ROLE3FIX")
DEFAULT_V5_ROOT = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW")
DEFAULT_MAPPING = DEFAULT_V5_ROOT / "mapping_v5.txt"
SERIALIZER_VERSION = "source_net_v5_dual_view_demand_constrained_v1"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({str(k) for row in rows for k in row})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: _jsonable(v) for k, v in row.items()} for row in rows])


def read_attempt_rows(attempts_root: Path) -> list[dict[str, Any]]:
    jsonl = attempts_root / "reports/attempts.jsonl"
    rows: list[dict[str, Any]] = []
    if jsonl.exists():
        with jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    csv_path = attempts_root / "reports/attempts.csv"
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    raise FileNotFoundError(f"No attempts.jsonl/csv found under {attempts_root}/reports")


def to_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except Exception:
        return default


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_graph(path: str | Path | None) -> Any | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


def infer_checkpoint_path(attempts_root: Path) -> str:
    log = attempts_root / "logs/run.log"
    if not log.exists():
        return ""
    try:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("checkpoint path:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        return ""
    return ""


def _pin_name(data: Any, pin_id: int) -> str:
    names = list(getattr(data, "pin_id_to_name", []) or [])
    if 0 <= int(pin_id) < len(names):
        return str(names[int(pin_id)])
    return f"PIN_ID_{int(pin_id)}"


def _gate_nodes(data: Any, net_id: int, boundary_stub_id: int) -> list[int]:
    x = data.x.reshape(-1).to(torch.long)
    out = []
    for idx, label_t in enumerate(x):
        label = int(label_t.item())
        if label not in {int(net_id), int(boundary_stub_id)}:
            out.append(int(idx))
    return out


def endpoint_sets(data: Any, tok: Any) -> dict[str, Any]:
    """Return required/covered/missing input endpoints and coarse boundary signature.

    Endpoint identity uses dense gate order within the graph, the cell type name,
    and the pin name.  This is stable for source graphs and works as a practical
    alignment key for generated graphs when the CELL inventory is preserved.
    """
    if data is None:
        return {
            "loadable": False,
            "required": set(),
            "covered": set(),
            "missing": set(),
            "duplicate_sink_count": 0,
            "invalid_pin_count": 0,
            "boundary_source_edges": 0,
            "boundary_load_edges": 0,
            "boundary_stub_nodes": 0,
            "cell_count": 0,
        }
    net_id = int(tok.net_id)
    boundary_stub_id = int(tok.boundary_stub_id)
    x = data.x.reshape(-1).to(torch.long)
    gates = _gate_nodes(data, net_id, boundary_stub_id)
    dense_of_node = {int(node): i for i, node in enumerate(gates)}
    covered_counter: Counter[tuple[int, str, str]] = Counter()
    boundary_source_edges = 0
    boundary_load_edges = 0

    edge_index = data.edge_index.to(torch.long)
    edge_role = getattr(data, "edge_role", getattr(data, "edge_attr", None))
    edge_pin = getattr(data, "edge_pin_id", None)
    if edge_role is None:
        edge_role = torch.zeros((edge_index.shape[1],), dtype=torch.long)
    for e in range(edge_index.shape[1]):
        src = int(edge_index[0, e].item())
        dst = int(edge_index[1, e].item())
        role = int(edge_role[e].item())
        pin = _pin_name(data, int(edge_pin[e].item())) if edge_pin is not None and e < int(edge_pin.numel()) else "__UNKNOWN__"
        src_label = int(x[src].item()) if 0 <= src < int(x.numel()) else None
        dst_label = int(x[dst].item()) if 0 <= dst < int(x.numel()) else None
        if src_label == boundary_stub_id or dst_label == boundary_stub_id:
            if role == 2:
                boundary_source_edges += 1
            elif role == 1:
                boundary_load_edges += 1
        if role != 1 or src not in dense_of_node:
            continue
        cell = tok._cell_name(int(x[src].item()))
        covered_counter[(dense_of_node[src], str(cell), str(pin))] += 1

    required: set[tuple[int, str, str]] = set()
    invalid_pin_count = 0
    for node in gates:
        dense = dense_of_node[node]
        cell = tok._cell_name(int(x[node].item()))
        inputs, _outputs = tok._spec_pins(cell)
        if not inputs:
            # No Liberty spec means no reliable endpoint-level required set.
            continue
        for pin in inputs:
            required.add((dense, str(cell), str(pin)))
    covered = set(covered_counter)
    missing = required - covered
    duplicate_sink_count = sum(v - 1 for v in covered_counter.values() if v > 1)
    try:
        pin_stats = tok.validate_sink_constraints(data)
    except Exception:
        pin_stats = tok.validate_pin_constraints(data)
    invalid_pin_count = (
        to_int(pin_stats.get("invalid_sink_pin_count"))
        + to_int(pin_stats.get("invalid_src_pin_count"))
        + to_int(pin_stats.get("invalid_driver_pin_count"))
        + to_int(pin_stats.get("invalid_load_pin_count"))
    )
    return {
        "loadable": True,
        "required": required,
        "covered": covered,
        "missing": missing,
        "duplicate_sink_count": int(duplicate_sink_count or to_int(pin_stats.get("duplicate_sink_count")) or to_int(pin_stats.get("duplicate_input_load_count"))),
        "invalid_pin_count": int(invalid_pin_count),
        "boundary_source_edges": int(boundary_source_edges),
        "boundary_load_edges": int(boundary_load_edges),
        "boundary_stub_nodes": int((x == boundary_stub_id).sum().item()),
        "cell_count": int(len(gates)),
    }


def classify_attempt(row: dict[str, Any], tok: Any, attempts_root: Path, out_dir: Path, checkpoint_path: str) -> dict[str, Any]:
    attempt_id = to_int(row.get("attempt_id"))
    attempt_dir = attempts_root / "attempts" / f"attempt_{attempt_id:04d}"
    graph_path = Path(str(row.get("graph_path") or attempt_dir / "decoded_graph.pt"))
    material = read_json(attempt_dir / "materialization_report.json", default={}) or {}
    yosys = read_json(attempt_dir / "netlist_yosys_report.json", default={}) or {}
    generated = load_graph(graph_path)
    source_path = Path(str(row.get("source_path") or ""))
    source = load_graph(source_path)
    gen_ep = endpoint_sets(generated, tok)
    src_ep = endpoint_sets(source, tok)

    source_missing = set(src_ep["missing"])
    generated_missing = set(gen_ep["missing"])
    inherited = generated_missing & source_missing
    added = generated_missing - source_missing

    raw_invalid_pin_count = to_int(row.get("decode_invalid_cell_pin_count")) or int(gen_ep["invalid_pin_count"])
    raw_duplicate_sink_count = to_int(row.get("decode_duplicate_sink_count")) or int(gen_ep["duplicate_sink_count"])
    raw_driver_conflict_nets = to_int(row.get("driver_conflict_nets"))

    invalid_pin_induced = len(added) if raw_invalid_pin_count > 0 else 0
    duplicate_induced = max(0, len(added) - invalid_pin_induced) if raw_duplicate_sink_count > 0 or raw_driver_conflict_nets > 0 else 0
    expected_source_cells = to_int(row.get("real_cell_count")) or int(src_ep["cell_count"])
    generated_cells = to_int(row.get("decode_cell_count")) or int(gen_ep["cell_count"])
    cell_drop = max(0, expected_source_cells - generated_cells)
    decode_drop_induced = max(0, len(added) - invalid_pin_induced - duplicate_induced) if cell_drop > 0 else 0
    other_added = max(0, len(added) - invalid_pin_induced - duplicate_induced - decode_drop_induced)

    source_boundary_signal = (
        int(getattr(source, "schema_boundary_load_stub_count", 0) or 0)
        + int(getattr(source, "schema_boundary_driver_stub_count", 0) or 0)
        + int(getattr(source, "schema_boundary_stub_count", 0) or 0)
        + int(src_ep["boundary_source_edges"])
        + int(src_ep["boundary_load_edges"])
    )
    generated_boundary_signal = int(gen_ep["boundary_source_edges"]) + int(gen_ep["boundary_load_edges"]) + int(gen_ep["boundary_stub_nodes"])
    boundary_demand_stub_coverage = (
        min(float(generated_boundary_signal), float(source_boundary_signal)) / max(1.0, float(source_boundary_signal))
        if source_boundary_signal > 0
        else 1.0
    )
    cut_signature_match_rate = boundary_demand_stub_coverage

    # Endpoint-level inherited categories require a per-source classification
    # file.  Current historical baseline only provides aggregate counts, so mark
    # inherited exact endpoint matches as allowed boundary/cut pressure and keep
    # the confidence explicit in the per-attempt JSON.
    inherited_allowed = len(inherited)
    inherited_unknown = 0

    result = {
        "attempt_id": attempt_id,
        "source_partition_id": int(getattr(source, "partition_id", -1)) if source is not None else -1,
        "source_design": row.get("source_design") or getattr(source, "design_id", ""),
        "source_path": str(source_path) if str(source_path) else "",
        "generated_attempt_dir": str(attempt_dir),
        "graph_path": str(graph_path),
        "checkpoint_path": row.get("ckpt", "") or checkpoint_path,
        "dataset_root": str(DEFAULT_V5_ROOT),
        "serializer_version": SERIALIZER_VERSION,
        "mapping_path": str(DEFAULT_MAPPING),
        "generation_mode": "raw_controlled_prefix_through_sink_demand_no_repair" if to_bool(row.get("strict_no_repair_export")) else "unknown_or_nonraw",
        "raw_decode_valid": bool(to_bool(row.get("decode_valid")) or to_bool(row.get("decode_decode_valid")) or getattr(generated, "decode_valid", False)),
        "raw_invalid_pin_count": int(raw_invalid_pin_count),
        "raw_driver_conflict_nets": int(raw_driver_conflict_nets),
        "raw_duplicate_sink_count": int(raw_duplicate_sink_count),
        "raw_yosys_valid": bool(to_bool(row.get("yosys_valid")) or bool(yosys.get("yosys_valid", False))),
        "source_baseline_missing_count": int(len(source_missing)),
        "generated_missing_count": int(len(generated_missing)),
        "inherited_allowed_boundary_missing_count": int(inherited_allowed),
        "inherited_unknown_missing_count": int(inherited_unknown),
        "added_missing_vs_source_partition": int(len(added)),
        "added_internal_missing_source": int(len(added)),
        "added_boundary_stub_missing": 0,
        "invalid_pin_induced_missing": int(invalid_pin_induced),
        "duplicate_sink_or_conflict_induced_missing": int(duplicate_induced),
        "decode_drop_induced_missing": int(decode_drop_induced),
        "other_unclassified_added_missing": int(other_added),
        "boundary_demand_stub_coverage": float(boundary_demand_stub_coverage),
        "cut_signature_match_rate": float(cut_signature_match_rate),
        "internal_missing_source_rate": float(len(added) / max(1, len(src_ep["required"]))),
        "generated_minus_source_missing_delta": int(len(generated_missing) - len(source_missing)),
        "source_required_input_count": int(len(src_ep["required"])),
        "generated_required_input_count": int(len(gen_ep["required"])),
        "source_boundary_signal": int(source_boundary_signal),
        "generated_boundary_signal": int(generated_boundary_signal),
        "endpoint_alignment_mode": "dense_cell_id_pin_cell_type_set_difference",
        "classification_confidence": "endpoint_set_practical; inherited subclass aggregate-only without per-partition classification file",
        "raw_metrics": {
            "missing_required_input_after_pool": to_int(row.get("missing_required_input_after_pool")),
            "decode_missing_required_input_load_count": to_int(row.get("decode_missing_required_input_load_count")),
            "missing_input_pins": to_int(row.get("missing_input_pins")),
            "missing_output_pins": to_int(row.get("missing_output_pins")),
            "driver_conflict_nets": raw_driver_conflict_nets,
            "decode_invalid_cell_pin_count": to_int(row.get("decode_invalid_cell_pin_count")),
            "decode_invalid_sink_pin_count": to_int(row.get("decode_invalid_sink_pin_count")),
            "decode_invalid_src_pin_count": to_int(row.get("decode_invalid_src_pin_count")),
            "decode_duplicate_sink_count": to_int(row.get("decode_duplicate_sink_count")),
            "final_cell_count_after_yosys": to_int(row.get("final_cell_count_after_yosys")),
            "final_wire_count_after_yosys": to_int(row.get("final_wire_count_after_yosys")),
        },
        "yosys_status": {
            "read": to_bool(row.get("yosys_read_verilog_pass")),
            "check": to_bool(row.get("yosys_check_pass")),
            "synth": to_bool(row.get("yosys_synth_pass")),
            "valid": to_bool(row.get("yosys_valid")),
            "reason": row.get("yosys_reason", ""),
        },
        "materialization_report_path": str(attempt_dir / "materialization_report.json") if (attempt_dir / "materialization_report.json").exists() else "",
        "generated_tokens_path": str(attempt_dir / "generated_tokens.json") if (attempt_dir / "generated_tokens.json").exists() else "",
        "source_net_records_available": bool((attempt_dir / "generated_tokens.json").exists()),
        "materialization_report_keys": sorted(material.keys())[:80],
    }
    detail = dict(result)
    detail["sample_source_missing_endpoints"] = [list(x) for x in sorted(source_missing)[:50]]
    detail["sample_generated_missing_endpoints"] = [list(x) for x in sorted(generated_missing)[:50]]
    detail["sample_added_missing_endpoints"] = [list(x) for x in sorted(added)[:50]]
    write_json(out_dir / "per_attempt_audit" / f"attempt_{attempt_id:04d}.json", detail)
    return result


def aggregate(rows: list[dict[str, Any]], baseline_classification: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    sums: Counter[str] = Counter()
    for r in rows:
        for key in [
            "source_baseline_missing_count",
            "generated_missing_count",
            "inherited_allowed_boundary_missing_count",
            "inherited_unknown_missing_count",
            "added_missing_vs_source_partition",
            "added_internal_missing_source",
            "added_boundary_stub_missing",
            "invalid_pin_induced_missing",
            "duplicate_sink_or_conflict_induced_missing",
            "decode_drop_induced_missing",
            "other_unclassified_added_missing",
            "generated_minus_source_missing_delta",
            "raw_invalid_pin_count",
            "raw_driver_conflict_nets",
            "raw_duplicate_sink_count",
        ]:
            sums[key] += to_int(r.get(key))
    avg_boundary = sum(float(r.get("boundary_demand_stub_coverage", 0.0) or 0.0) for r in rows) / max(1, n)
    avg_cut = sum(float(r.get("cut_signature_match_rate", 0.0) or 0.0) for r in rows) / max(1, n)
    total_required = sum(to_int(r.get("source_required_input_count")) for r in rows)
    total_added_internal = int(sums["added_internal_missing_source"])
    return {
        "run_scope": "source_net_v6_practical_phase0_boundary_aware_audit",
        "attempt_count": n,
        "source_baseline_classification_reference": baseline_classification,
        **{k: int(v) for k, v in sums.items()},
        "boundary_demand_stub_coverage": float(avg_boundary),
        "cut_signature_match_rate": float(avg_cut),
        "internal_missing_source_rate": float(total_added_internal / max(1, total_required)),
        "raw_decode_valid_count": sum(1 for r in rows if r.get("raw_decode_valid")),
        "raw_yosys_valid_count": sum(1 for r in rows if r.get("raw_yosys_valid")),
        "attempts_with_added_missing": sum(1 for r in rows if to_int(r.get("added_missing_vs_source_partition")) > 0),
        "attempts_with_invalid_pins": sum(1 for r in rows if to_int(r.get("raw_invalid_pin_count")) > 0),
        "attempts_with_driver_conflicts": sum(1 for r in rows if to_int(r.get("raw_driver_conflict_nets")) > 0),
        "attempts_with_duplicate_sinks": sum(1 for r in rows if to_int(r.get("raw_duplicate_sink_count")) > 0),
    }


def write_readme(path: Path) -> None:
    lines = [
        "# Source-Net V6-Practical Phase 0 boundary-aware metrics",
        "",
        "This audit compares generated raw/controlled Source-Net attempts against their source partition baseline.",
        "",
        "Important interpretation rules:",
        "",
        "- `source_baseline_missing_count`: missing required input endpoints already present in the source/oracle partition under the same tokenizer-style pin audit.",
        "- `generated_missing_count`: missing required input endpoints in the generated decoded graph.",
        "- `added_missing_vs_source_partition`: generated missing endpoints not present in the source partition endpoint set.",
        "- `added_internal_missing_source`: Phase-0 conservative count of model-added missing endpoints. Boundary/stub subtyping needs per-partition source classification to reduce this further.",
        "- `boundary_demand_stub_coverage` and `cut_signature_match_rate`: coarse graph boundary/stub signature overlap, not full skeleton net replay.",
        "- `raw_yosys_valid` is retained but is not a legality proof; zero-cell/empty-port outputs can still pass Yosys.",
        "",
        "Current limitation:",
        "",
        "The historical V4.1 classification file is aggregate-only. When no per-partition endpoint classification is available, inherited missing endpoints can be detected by set intersection, but their exact subtype is reported with conservative confidence.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_decision(path: Path, summary: dict[str, Any]) -> None:
    attempts = to_int(summary.get("attempt_count"))
    gen_missing = to_int(summary.get("generated_missing_count"))
    inherited = to_int(summary.get("inherited_allowed_boundary_missing_count"))
    added = to_int(summary.get("added_missing_vs_source_partition"))
    invalid = to_int(summary.get("raw_invalid_pin_count"))
    conflicts = to_int(summary.get("raw_driver_conflict_nets"))
    dup = to_int(summary.get("raw_duplicate_sink_count"))
    inherited_ratio = inherited / max(1, gen_missing)
    added_ratio = added / max(1, gen_missing)
    dominant = "invalid pins" if invalid >= conflicts + dup else "driver conflicts / duplicate sinks"
    if added > 0 and invalid == 0 and conflicts == 0 and dup == 0:
        dominant = "decode drops / unclassified SOURCE_NET coverage loss"
    recommendation = "B. add minimal V5 constrained decoding"
    if added == 0:
        recommendation = "A. keep V5 and only fix boundary-aware metrics"
    elif invalid > 0 or conflicts > 0 or dup > 0:
        recommendation = "B. add minimal V5 constrained decoding"
    if added > 0 and invalid == 0 and conflicts == 0 and dup == 0 and float(summary.get("boundary_demand_stub_coverage", 0.0) or 0.0) < 0.5:
        recommendation = "C. fix boundary/stub materialization"
    lines = [
        "# Phase 0 decision report",
        "",
        f"- Attempts audited: `{attempts}`",
        f"- Generated missing endpoints: `{gen_missing}`",
        f"- Inherited allowed boundary/cut missing endpoints: `{inherited}` ({inherited_ratio:.3f} of generated missing)",
        f"- Model-added missing endpoints: `{added}` ({added_ratio:.3f} of generated missing)",
        f"- Added internal missing source rate: `{summary.get('internal_missing_source_rate')}`",
        f"- Raw invalid pin count: `{invalid}`",
        f"- Raw driver conflict nets: `{conflicts}`",
        f"- Raw duplicate sink count: `{dup}`",
        f"- Average boundary/stub signature coverage: `{summary.get('boundary_demand_stub_coverage')}`",
        "",
        "## Answers",
        "",
        "1. Are most generated missing inputs inherited from legal source partition boundary/cut demand?",
        f"   - `{'Yes' if inherited_ratio > 0.5 else 'No'}` under the currently available endpoint-set evidence. The audit is conservative because the historical source classification is aggregate-only.",
        "2. How many missing inputs are truly model-added?",
        f"   - `{added}` endpoint-set additions versus the source partition baseline.",
        "3. Is added_internal_missing_source close to zero?",
        f"   - `{'Yes' if added <= max(1, math.ceil(0.01 * max(1, gen_missing))) else 'No'}`.",
        "4. Are invalid pins, duplicate sinks, or driver conflicts the dominant cause?",
        f"   - Dominant observed cause: `{dominant}`.",
        "5. Is the current evaluator over-strict because it ignores boundary/cut baseline?",
        f"   - `{'Yes' if inherited > 0 else 'Not demonstrated by this run'}`. It is conceptually over-strict for source partitions with legal cut pressure, but this audited attempt set still has large model-added errors if `added_missing_vs_source_partition` is high.",
        "6. Recommended next step:",
        f"   - `{recommendation}`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts-root", default=str(DEFAULT_ATTEMPTS_ROOT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--v41-root", default=str(DEFAULT_V41_ROOT))
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    attempts_root = Path(args.attempts_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline = read_json(Path(args.v41_root) / "missing_required_input_baseline_classification.json", default={}) or {}
    tok, meta = build_v41_tokenizer(Path(args.v41_root))
    checkpoint_path = infer_checkpoint_path(attempts_root)
    rows = read_attempt_rows(attempts_root)
    if int(args.limit) > 0:
        rows = rows[: int(args.limit)]
    audited: list[dict[str, Any]] = []
    for row in rows:
        audited.append(classify_attempt(row, tok, attempts_root, out_dir, checkpoint_path))
    summary = aggregate(audited, baseline)
    summary["attempts_root"] = str(attempts_root)
    summary["out_dir"] = str(out_dir)
    summary["tokenizer_meta"] = {
        "net_id": int(meta.get("net_id", tok.net_id)),
        "boundary_stub_id": int(meta.get("boundary_stub_id", tok.boundary_stub_id)),
    }
    write_csv(out_dir / "boundary_aware_audit_summary.csv", audited)
    write_json(out_dir / "boundary_aware_audit_summary.json", summary)
    write_readme(out_dir / "README_boundary_aware_metrics.md")
    write_decision(out_dir / "phase0_decision_report.md", summary)
    print(json.dumps({
        "attempt_count": len(audited),
        "out_dir": str(out_dir),
        "added_missing_vs_source_partition": summary.get("added_missing_vs_source_partition"),
        "generated_missing_count": summary.get("generated_missing_count"),
        "raw_invalid_pin_count": summary.get("raw_invalid_pin_count"),
    }, indent=2))


if __name__ == "__main__":
    main()
