#!/usr/bin/env python3
"""Summarize final Source-Net V6.1 decoder-constraint ablations.

This script intentionally does not reuse the old checkpoint-6000 preliminary
summarizer.  Final D0 is the best7epoch topology-safe main run, while D1-D6 are
the paired best7epoch final decoder ablations.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


BASE = Path("/path/to/eda_synthesis_baselines")
D0_ROOT = BASE / "results/source_net_v61/topology_safe_mask_n1024_best7epoch"
D_ROOT = BASE / "results/source_net_v61/decoder_ablation_best7epoch_final_20260706"
OUT = D_ROOT / "summary_final"
D2_TIED_INPUT_DIAG = (
    D_ROOT
    / "D2_v61_d2_no_same_cell_exclusion/free_run"
    / "tied_input_yosys_diagnostic/tied_input_yosys_summary.json"
)

RUNS = [
    {
        "id": "D0",
        "grammar_mode": "v61_d0_topology_safe",
        "disabled": "none",
        "path": D0_ROOT,
    },
    {
        "id": "D1",
        "grammar_mode": "v61_d1_no_gale_ryser",
        "disabled": "Gale-Ryser lookahead",
        "path": D_ROOT / "D1_v61_d1_no_gale_ryser/free_run",
    },
    {
        "id": "D2",
        "grammar_mode": "v61_d2_no_same_cell_exclusion",
        "disabled": "same-cell same-source exclusion",
        "path": D_ROOT / "D2_v61_d2_no_same_cell_exclusion/free_run",
    },
    {
        "id": "D3",
        "grammar_mode": "v61_d3_no_source_budget_mask",
        "disabled": "per-source load-count quota mask",
        "path": D_ROOT / "D3_v61_d3_no_source_budget_mask/free_run",
    },
    {
        "id": "D4",
        "grammar_mode": "v61_d4_no_demand_exactly_once_mask",
        "disabled": "demand exactly-once mask",
        "path": D_ROOT / "D4_v61_d4_no_demand_exactly_once_mask/free_run",
    },
    {
        "id": "D5",
        "grammar_mode": "v61_d5_no_completion_eos_gate",
        "disabled": "completion EOS gate",
        "path": D_ROOT / "D5_v61_d5_no_completion_eos_gate/free_run",
    },
    {
        "id": "D6",
        "grammar_mode": "v61_d6_no_topology_safety",
        "disabled": "self-drive and combinational-cycle masks",
        "path": D_ROOT / "D6_v61_d6_no_topology_safety/free_run",
    },
]

BOOL_FIELDS = [
    "token_decode_valid",
    "section_complete",
    "source_load_full_coverage",
    "demand_exactly_once",
    "EOS_validity",
    "verify_only_export_pass",
    "strict_pass",
    "yosys_valid",
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for report_path in sorted((path / "attempts").glob("attempt_*/report.json")):
        rows.append(read_json(report_path))
    return rows


def rate(num: int | float, den: int) -> float | None:
    return float(num) / float(den) if den else None


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def count_bool(rows: list[dict[str, Any]], field: str) -> int:
    return sum(bool(row.get(field)) for row in rows)


def row_topology(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("topology")
    return value if isinstance(value, dict) else {}


def external_yosys_tool_rate(spec: dict[str, Any], default_rate: float | None) -> float | None:
    """True external Yosys read/check acceptance.

    D2 needs a special diagnostic because the default evaluator stopped before
    Yosys when the V6.1/PANDA same-source-per-cell prior was violated.  That
    prior is not a general Verilog/Yosys illegality, so the external tool rate
    comes from the allow-tied-input diagnostic.
    """
    if spec["id"] == "D2" and D2_TIED_INPUT_DIAG.is_file():
        diag = read_json(D2_TIED_INPUT_DIAG)
        return diag.get("yosys_accept_read_check")
    return default_rate


def external_topology_safe_rate(spec: dict[str, Any], default_rate: float | None) -> float | None:
    if spec["id"] == "D2" and D2_TIED_INPUT_DIAG.is_file():
        diag = read_json(D2_TIED_INPUT_DIAG)
        return diag.get("topology_safe")
    return default_rate


def summarize_run(spec: dict[str, Any]) -> dict[str, Any]:
    path = Path(spec["path"])
    gen_path = path / "generation_report.json"
    gen = read_json(gen_path) if gen_path.is_file() else {}
    rows = load_rows(path)
    attempts = len(rows)
    requested = int(gen.get("requested_samples") or 1024)

    bool_counts = {field: count_bool(rows, field) for field in BOOL_FIELDS}
    bool_rates = {field: rate(value, attempts) for field, value in bool_counts.items()}

    failure_counter = Counter(
        (row.get("failure_stage") or "success")
        for row in rows
        if not bool(row.get("strict_pass"))
    )
    all_stage_counter = Counter(row.get("failure_stage") or "success" for row in rows)

    generation_dead_end_stages = {"generation_error", "mask_failure", "timeout"}
    generation_dead_end_count = sum(
        1 for row in rows if (row.get("failure_stage") or "") in generation_dead_end_stages
    )
    incomplete_or_decode_fail_count = sum(
        1
        for row in rows
        if (not bool(row.get("token_decode_valid")))
        or (not bool(row.get("section_complete")))
        or (not bool(row.get("EOS_validity")))
    )
    max_length_no_eos_count = sum(
        1
        for row in rows
        if int(row.get("sequence_length") or 0) >= 24576
        and not bool(row.get("EOS_validity"))
    )

    demand_consistency_fail_count = attempts - bool_counts["demand_exactly_once"]
    full_load_fail_count = attempts - bool_counts["source_load_full_coverage"]

    source_budget_violation_total = sum(
        int(row.get("source_budget_violation") or 0) for row in rows
    )
    source_budget_violation_attempts = sum(
        int(row.get("source_budget_violation") or 0) > 0 for row in rows
    )
    same_net_reuse_total = sum(
        int(row.get("same_cell_same_net_reuse") or 0) for row in rows
    )
    same_net_reuse_attempts = sum(
        int(row.get("same_cell_same_net_reuse") or 0) > 0 for row in rows
    )
    demand_total = sum(int(row.get("demand_count") or 0) for row in rows)

    self_drive_total = sum(int(row_topology(row).get("self_drive_count") or 0) for row in rows)
    self_drive_attempts = sum(
        int(row_topology(row).get("self_drive_count") or 0) > 0 for row in rows
    )
    comb_self_drive_total = sum(
        int(row_topology(row).get("combinational_self_drive_count") or 0)
        for row in rows
    )
    cyclic_scc_total = sum(
        int(row_topology(row).get("combinational_cyclic_scc_count") or 0)
        for row in rows
    )
    cyclic_scc_attempts = sum(
        int(row_topology(row).get("combinational_cyclic_scc_count") or 0) > 0
        for row in rows
    )
    topology_evaluated_count = sum(bool(row_topology(row)) for row in rows)
    cycle_free_count = sum(
        bool(row_topology(row).get("combinational_cycle_free"))
        for row in rows
        if row_topology(row)
    )
    topology_safe_count = sum(
        int(row_topology(row).get("self_drive_count") or 0) == 0
        and int(row_topology(row).get("combinational_cyclic_scc_count") or 0) == 0
        for row in rows
        if row_topology(row)
    )
    panda_valid_count = sum(
        bool(row.get("strict_pass"))
        and bool(row_topology(row))
        and int(row_topology(row).get("self_drive_count") or 0) == 0
        and int(row_topology(row).get("combinational_cyclic_scc_count") or 0) == 0
        for row in rows
    )

    if failure_counter:
        main_failure = failure_counter.most_common(1)[0][0]
    elif self_drive_attempts or cyclic_scc_attempts:
        main_failure = "topology_safety_violation"
    elif same_net_reuse_attempts:
        main_failure = "same_cell_same_net_reuse"
    elif source_budget_violation_attempts:
        main_failure = "source_budget"
    elif attempts == requested and bool_counts["strict_pass"] == attempts:
        main_failure = "success"
    else:
        main_failure = "incomplete"

    seq_lengths = [int(row.get("sequence_length") or 0) for row in rows]
    gen_seconds = [float(row.get("generation_seconds") or 0.0) for row in rows]

    return {
        "id": spec["id"],
        "grammar_mode": spec["grammar_mode"],
        "disabled": spec["disabled"],
        "path": str(path),
        "status": gen.get("status", "missing" if not gen else "unknown"),
        "requested_attempts": requested,
        "attempts": attempts,
        "complete": bool(attempts == requested and gen.get("status") == "complete"),
        "decode_valid_rate": bool_rates["token_decode_valid"],
        "section_complete_rate": bool_rates["section_complete"],
        "full_load_coverage_rate": bool_rates["source_load_full_coverage"],
        "demand_consistency_rate": bool_rates["demand_exactly_once"],
        "demand_consistency_fail_rate": rate(demand_consistency_fail_count, attempts),
        "demand_consistency_fail_count": demand_consistency_fail_count,
        # Legacy aliases retained so older downstream notebooks do not break.
        "demand_once_rate": bool_rates["demand_exactly_once"],
        "duplicate_demand_violation_rate": rate(demand_consistency_fail_count, attempts),
        "duplicate_demand_violation_count": demand_consistency_fail_count,
        "dead_end_generation_rate": rate(generation_dead_end_count, attempts),
        "dead_end_generation_count": generation_dead_end_count,
        "incomplete_or_decode_fail_rate": rate(incomplete_or_decode_fail_count, attempts),
        "incomplete_or_decode_fail_count": incomplete_or_decode_fail_count,
        "max_length_no_eos_rate": rate(max_length_no_eos_count, attempts),
        "max_length_no_eos_count": max_length_no_eos_count,
        "budget_violation_attempt_rate": rate(source_budget_violation_attempts, attempts),
        "budget_violation_attempt_count": source_budget_violation_attempts,
        "budget_violation_total": source_budget_violation_total,
        "budget_violation_per_demand": rate(source_budget_violation_total, demand_total),
        "same_net_reuse_attempt_rate": rate(same_net_reuse_attempts, attempts),
        "same_net_reuse_attempt_count": same_net_reuse_attempts,
        "same_net_reuse_total": same_net_reuse_total,
        "same_net_reuse_per_demand": rate(same_net_reuse_total, demand_total),
        "self_drive_attempt_rate": rate(self_drive_attempts, attempts),
        "self_drive_attempt_count": self_drive_attempts,
        "self_drive_total": self_drive_total,
        "combinational_self_drive_total": comb_self_drive_total,
        "cyclic_scc_attempt_rate": rate(cyclic_scc_attempts, attempts),
        "cyclic_scc_attempt_count": cyclic_scc_attempts,
        "cyclic_scc_total": cyclic_scc_total,
        "topology_evaluated_count": topology_evaluated_count,
        "topology_evaluated_rate": rate(topology_evaluated_count, attempts),
        "topology_safe_attempt_rate": rate(topology_safe_count, attempts),
        "semantic_topology_safe_rate": external_topology_safe_rate(
            spec, rate(topology_safe_count, attempts)
        ),
        "topology_safe_attempt_count": topology_safe_count,
        "cycle_free_rate_eval": rate(cycle_free_count, topology_evaluated_count),
        "topology_safe_rate_eval": rate(topology_safe_count, topology_evaluated_count),
        "verify_only_rate": bool_rates["verify_only_export_pass"],
        "structural_strict_rate": bool_rates["strict_pass"],
        "panda_valid_rate": rate(panda_valid_count, attempts),
        "panda_valid_count": panda_valid_count,
        "strict_rate": bool_rates["strict_pass"],
        "yosys_rate": bool_rates["yosys_valid"],
        "yosys_tool_accept_rate": external_yosys_tool_rate(spec, bool_rates["yosys_valid"]),
        "eos_validity_rate": bool_rates["EOS_validity"],
        "failure_stage_breakdown": dict(sorted(failure_counter.items())),
        "all_stage_breakdown": dict(sorted(all_stage_counter.items())),
        "main_failure": main_failure,
        "sequence_length_mean": sum(seq_lengths) / attempts if attempts else None,
        "sequence_length_max": max(seq_lengths) if seq_lengths else None,
        "generation_seconds_total": sum(gen_seconds),
        "generation_seconds_mean": sum(gen_seconds) / attempts if attempts else None,
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    main_ids = {"D0", "D2", "D3", "D5", "D6"}
    main_rows = [row for row in rows if row["id"] in main_ids]
    compact_cols = [
        ("ID", "id"),
        ("Disabled", "disabled"),
        ("Decode valid ↑", "decode_valid_rate"),
        ("Assignment complete ↑", "full_load_coverage_rate"),
        ("Partial-assignment consistency ↑", "demand_consistency_rate"),
        ("Structural strict ↑", "structural_strict_rate"),
        ("Topology-safe ↑", "semantic_topology_safe_rate"),
        ("PANDA-valid ↑", "panda_valid_rate"),
        ("Yosys tool accept ↑", "yosys_tool_accept_rate"),
        ("Main failure", "main_failure"),
    ]
    candidate_cols = [
        ("ID", "id"),
        ("Disabled", "disabled"),
        ("Decode valid ↑", "decode_valid_rate"),
        ("Full-load coverage ↑", "full_load_coverage_rate"),
        ("Dead-end gen ↓", "dead_end_generation_rate"),
        ("Incomplete/decode fail ↓", "incomplete_or_decode_fail_rate"),
        ("Partial-assignment consistency fail ↓", "demand_consistency_fail_rate"),
        ("Budget viol. ↓", "budget_violation_attempt_rate"),
        ("Same-net reuse ↓", "same_net_reuse_attempt_rate"),
        ("Self-drive ↓", "self_drive_attempt_rate"),
        ("Cyclic SCC ↓", "cyclic_scc_attempt_rate"),
        ("Structural strict ↑", "structural_strict_rate"),
        ("PANDA-valid ↑", "panda_valid_rate"),
        ("Yosys tool accept ↑", "yosys_tool_accept_rate"),
        ("Main failure", "main_failure"),
    ]
    diagnostic_cols = [
        ("ID", "id"),
        ("Attempts", "attempts"),
        ("Budget viol. total", "budget_violation_total"),
        ("Budget / demand", "budget_violation_per_demand"),
        ("Same-net total", "same_net_reuse_total"),
        ("Self-drive total", "self_drive_total"),
        ("Comb. self-drive total", "combinational_self_drive_total"),
        ("Cyclic SCC total", "cyclic_scc_total"),
        ("Topology eval.", "topology_evaluated_count"),
        ("Topology-safe / all ↑", "topology_safe_attempt_rate"),
        ("Cycle-free among eval ↑", "cycle_free_rate_eval"),
        ("Topology-safe among eval ↑", "topology_safe_rate_eval"),
        ("Maxlen no-EOS ↓", "max_length_no_eos_rate"),
        ("EOS valid ↑", "eos_validity_rate"),
        ("Verify-only ↑", "verify_only_rate"),
        ("Seq len mean", "sequence_length_mean"),
        ("Seq len max", "sequence_length_max"),
    ]

    def main_symptom(row: dict[str, Any]) -> str:
        rid = row["id"]
        if rid == "D0":
            return "none"
        if rid == "D1":
            return "no measurable effect"
        if rid == "D2":
            return (
                f"same-net reuse {fmt(row['same_net_reuse_attempt_rate'], 3)}; "
                f"{row['same_net_reuse_total']} total"
            )
        if rid == "D3":
            return (
                f"decode/incomplete fail {fmt(row['incomplete_or_decode_fail_rate'], 3)}; "
                f"maxlen no-EOS {fmt(row['max_length_no_eos_rate'], 3)}"
            )
        if rid == "D4":
            return "guarded by other ledgers"
        if rid == "D5":
            return (
                f"assignment incomplete {fmt(1.0 - row['full_load_coverage_rate'], 3)}; "
                f"demand consistency fail {fmt(row['demand_consistency_fail_rate'], 3)}"
            )
        if rid == "D6":
            return (
                f"self-drive {fmt(row['self_drive_attempt_rate'], 3)}; "
                f"cyclic SCC {fmt(row['cyclic_scc_attempt_rate'], 3)}"
            )
        return str(row.get("main_failure") or "")

    def display_failure(row: dict[str, Any]) -> str:
        mapping = {
            "success": "Success",
            "same_cell_same_net_reuse": "V6.1 matching-prior violation",
            "token_decode": "Decode failure / infeasible assignment",
            "source_budget": "Decode failure / infeasible assignment",
            "source_load_full_coverage": "Incomplete assignment",
            "topology_safety_violation": "Topology safety violation",
            "incomplete": "Incomplete",
        }
        return mapping.get(str(row.get("main_failure") or ""), str(row.get("main_failure") or ""))

    def table_for_rows(table_rows: list[dict[str, Any]], cols: list[tuple[str, str]]) -> str:
        lines = []
        lines.append("| " + " | ".join(title for title, _ in cols) + " |")
        lines.append("|" + "|".join(["---"] + ["---:" for _ in cols[1:]]) + "|")
        for row in table_rows:
            values = []
            for _, key in cols:
                value = (
                    main_symptom(row)
                    if key == "main_symptom"
                    else row.get(key)
                )
                if key in {"id", "disabled", "main_failure", "main_symptom"}:
                    values.append(display_failure(row) if key == "main_failure" else str(value))
                else:
                    values.append(fmt(value))
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    md = [
        "# Source-Net V6.1 final decoder ablation summary",
        "",
        "Scope: D0 uses `topology_safe_mask_n1024_best7epoch`; D1-D6 use "
        "`decoder_ablation_best7epoch_final_20260706`. All metrics use all "
        "1024 attempts as denominator unless explicitly marked as a total or "
        "per-demand diagnostic.",
        "",
        "Definitions: `Assignment complete` means every SOURCE_LOAD demand is "
        "covered. `Partial-assignment consistency = 1 - PartialAssignmentConsistencyFail`; "
        "it checks only the assignments that were actually emitted, capturing "
        "duplicate demand assignment or demand-ledger inconsistency. It does not "
        "require complete demand coverage and must not be read as an exact-once "
        "coverage metric. `Structural strict` covers syntax/format, "
        "typed object references, pin-slot coverage, source capacity, assignment "
        "consistency, and the V6.1/PANDA single-source-per-cell matching prior. "
        "`Topology-safe` means no illegal self-drive and no combinational cyclic "
        "SCC. `PANDA-valid = StructuralStrict ∧ TopologySafe`; its denominator is "
        "always all 1024 attempts. For D2, `Topology-safe` is computed in the "
        "allow-tied-input diagnostic and remains separate from the V6.1/PANDA "
        "matching prior. `Yosys tool accept` is the external Verilog "
        "read/check acceptance rate over all attempts. For D2, it is measured by "
        "a separate allow-tied-input export diagnostic because same-source-to-one-"
        "cell multi-pin reuse is a PANDA matching-prior violation, not a general "
        "Verilog illegality.",
        "",
        "## Recommended main table",
        "",
        table_for_rows(main_rows, compact_cols),
        "",
        "## Main symptom notes",
        "",
        "- D2: removing the V6.1 single-source-per-cell matching prior allowed "
        "one source/net to feed multiple input pins of one cell in "
        f"{fmt(next(row for row in rows if row['id'] == 'D2')['same_net_reuse_attempt_rate'], 4)} "
        "of attempts. A separate allow-tied-input diagnostic showed Yosys "
        "read/check acceptance of "
        f"{fmt(next(row for row in rows if row['id'] == 'D2')['yosys_tool_accept_rate'], 4)}; "
        "therefore this is reported as a PANDA policy violation rather than a "
        "general netlist illegality.",
        "- D3: removing the per-source load-count quota mask does not disable the "
        "global or topology residual-feasibility checks. Instead, it allows each "
        "SOURCE_LOAD group to declare an arbitrary assignment count rather than "
        "the source's declared quota. These quota-free prefixes can leave the "
        "remaining assignment state impossible to close and are later rejected by "
        "decoding or strict validation: "
        f"{fmt(next(row for row in rows if row['id'] == 'D3')['incomplete_or_decode_fail_rate'], 4)} "
        "of attempts were decode/incomplete failures, including "
        f"{fmt(next(row for row in rows if row['id'] == 'D3')['max_length_no_eos_rate'], 4)} "
        "max-length no-EOS cases.",
        "- D5: disabling the completion EOS gate left "
        f"{fmt(1.0 - next(row for row in rows if row['id'] == 'D5')['full_load_coverage_rate'], 4)} "
        "of assignments incomplete while most remaining demand ledgers stayed "
        "consistent.",
        "- D6: disabling topology masks introduced self-drive in "
        f"{fmt(next(row for row in rows if row['id'] == 'D6')['self_drive_attempt_rate'], 4)} "
        "of attempts and cyclic SCCs in "
        f"{fmt(next(row for row in rows if row['id'] == 'D6')['cyclic_scc_attempt_rate'], 4)} "
        "of attempts, despite Yosys passing all outputs.",
        "",
        "## Full candidate metric table",
        "",
        table_for_rows(rows, candidate_cols),
        "",
        "## Diagnostic table",
        "",
        table_for_rows(rows, diagnostic_cols),
        "",
        "## Failure stage breakdown",
        "",
    ]
    for row in rows:
        md.append(f"- {row['id']} `{row['grammar_mode']}`: "
                  f"`{json.dumps(row['failure_stage_breakdown'], sort_keys=True)}`")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [summarize_run(spec) for spec in RUNS]
    payload = {
        "status": "complete" if all(row["complete"] for row in rows) else "incomplete",
        "scope": {
            "attempts": 1024,
            "d0_root": str(D0_ROOT),
            "d1_d6_root": str(D_ROOT),
            "failed_attempts_in_denominator": True,
            "repair": "none",
        },
        "rows": rows,
    }
    (OUT / "decoder_ablation_final_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_csv(rows, OUT / "decoder_ablation_final_summary.csv")
    write_markdown(rows, OUT / "decoder_ablation_final_summary.md")
    print(OUT / "decoder_ablation_final_summary.md")
    if payload["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
