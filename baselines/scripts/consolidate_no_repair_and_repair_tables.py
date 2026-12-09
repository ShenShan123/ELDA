#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path


BASE = Path("/path/to/eda_synthesis_baselines")
BURDEN = BASE / (
    "reports/final_baseline/deterministic_repair_burden_20260630/"
    "deterministic_repair_burden_summary.json"
)
OUT = BASE / "reports/final_baseline/no_repair_vs_repair_consolidated_20260630"


def main() -> None:
    payload = json.loads(BURDEN.read_text())
    rows = []
    for model in payload["models"]:
        attempts = int(model["attempt_count"])
        repair_needed_rate = float(model["repair_needed_rate"])
        no_repair_count = round(attempts * (1.0 - repair_needed_rate))
        rows.append({
            "model": model["model"],
            "attempt_count": attempts,
            "no_repair_completion_count": no_repair_count,
            "no_repair_completion_rate": no_repair_count / attempts,
            "repair_needed_rate": repair_needed_rate,
            "repair_ops_per_attempt": float(model["repair_op_count_per_attempt"]),
            "repaired_verilog_rate": float(model["repaired_verilog_rate"]),
            "repaired_yosys_check_rate": float(
                model["repaired_yosys_check_pass_rate"]
            ),
            "repaired_fanout_tv": float(model["repaired_net_fanout_hist_TV"]),
            "protocol_role": (
                "interim repair-free reference"
                if repair_needed_rate == 0.0
                else "diagnostic deterministic completion only"
            ),
        })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "no_repair_vs_repair.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "no_repair_vs_repair.json").write_text(
        json.dumps({
            "diagnostic_only": True,
            "primary_metric": "no_repair_completion_rate",
            "repair_results_are_not_generation_quality": True,
            "rows": rows,
        }, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# No-repair 与 deterministic repair 对照",
        "",
        "Repair 结果仅作诊断，不作为主生成质量指标。`no_repair_completion` 定义为",
        "deterministic completion pipeline 报告无需任何 repair operation 的 attempt。",
        "",
        "| Model | Attempts | No-repair completion | Repair needed | Repair ops/attempt | Repaired Yosys check |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['attempt_count']} | "
            f"{row['no_repair_completion_count']} "
            f"({row['no_repair_completion_rate']:.4f}) | "
            f"{row['repair_needed_rate']:.4f} | "
            f"{row['repair_ops_per_attempt']:.2f} | "
            f"{row['repaired_yosys_check_rate']:.4f} |"
        )
    lines.extend([
        "",
        "注意：该表不能替代各方法原生 strict parser/verify-only/Yosys 主表；尤其 generic",
        "graph baseline 的 no-repair completion 失败包含接口信息缺失，不等同于图生成失败。",
    ])
    (OUT / "no_repair_vs_repair.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
