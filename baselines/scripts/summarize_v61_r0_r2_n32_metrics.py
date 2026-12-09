#!/usr/bin/env python3
"""Build the aligned checkpoint-6000 R0-R4 n=32 ablation Table 1."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from autograph.datamodules.data.circuit_source_net_v61_schema import decode_v61


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
sys.path.insert(0, str(AUTOGRAPH))

OUT = BASE / "results/source_net_v61/ablation_screening_pre_final/table1_r0_r4_n32"
REFERENCE = BASE / "results/source_net_v61/oracle_roundtrip_clean_n2048_strict"
RUNS = {
    "R0 Full V6.1": {
        "root": BASE / "results/source_net_v61/decoder_ablation_checkpoint6000_preliminary/v61_d0_full/free_run",
        "config": AUTOGRAPH / "logs/train/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/llama-s/0/runs/2026-06-29_12-30-01/.hydra/config.yaml",
    },
    "R1 No boundary identity": {
        "root": BASE / "results/source_net_v61/ablation_screening_pre_final/R1_single_boundary_fix_v2/free_run",
        "config": AUTOGRAPH / "logs/train/V61_R1_6000_SCREEN/llama-s/0/runs/2026-06-30_16-09-48/csv_logs/version_0/hparams.yaml",
    },
    "R2 No per-source budget": {
        "root": BASE / "results/source_net_v61/ablation_screening_pre_final/R2_basic_no_feasibility_n32/free_run",
        "config": AUTOGRAPH / "logs/train/V61_R2_6000_SCREEN/llama-s/0/runs/2026-06-30_15-45-18/csv_logs/version_0/hparams.yaml",
    },
    "R3 No full-load assignment": {
        "root": BASE / "results/source_net_v61/ablation_screening_pre_final/R3_grammar_validated/free_run",
        "config": AUTOGRAPH / "logs/train/V61_R3_6000_SCREEN/llama-s/0/runs/2026-06-30_21-46-41/csv_logs/version_0/hparams.yaml",
    },
    "R4 Cell-level demand": {
        "root": BASE / "results/source_net_v61/ablation_screening_pre_final/R4_grammar_validated/free_run",
        "config": AUTOGRAPH / "logs/train/V61_R4_6000_SCREEN_RETRY/llama-s/0/runs/2026-07-01_10-10-14/csv_logs/version_0/hparams.yaml",
    },
}


def tv(left: Counter, right: Counter) -> float:
    nl, nr = sum(left.values()), sum(right.values())
    return 0.5 * sum(abs(left[k] / nl - right[k] / nr) for k in set(left) | set(right))


def graph_degree_hist(graph) -> Counter:
    degrees = [0] * int(graph.num_nodes)
    for u, v in graph.edge_index.detach().cpu().t().tolist():
        if int(u) != int(v):
            degrees[int(u)] += 1
            degrees[int(v)] += 1
    return Counter(degrees)


def graph_signature(graph) -> str:
    edges = sorted((int(u), int(v)) for u, v in graph.edge_index.detach().cpu().t().tolist())
    labels = graph.x.detach().cpu().reshape(-1).tolist() if getattr(graph, "x", None) is not None else []
    blob = json.dumps({"labels": labels, "edges": edges}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def payload_fanouts(payload: dict) -> Counter:
    by_source = {source["source_id"]: 0 for source in payload["sources"]}
    for source_net in payload["source_nets"]:
        count = sum(len(chunk["demand_ids"]) for chunk in source_net["chunks"])
        by_source[source_net["source_id"]] = int(count)
    return Counter(by_source.values())


def load_tokenizer(config: Path):
    loaded = OmegaConf.load(config)
    cfg = loaded.cfg if "cfg" in loaded else loaded
    datamodule = instantiate(cfg.datamodule)
    datamodule.prepare_data()
    datamodule.setup("fit")
    return datamodule.tokenizer


def reference_metrics() -> tuple[Counter, Counter]:
    degree_hist, fanout_hist = Counter(), Counter()
    samples = sorted(REFERENCE.glob("sample_*/serialized_v61.json"))
    assert len(samples) == 2048, len(samples)
    for payload_path in samples:
        graph_path = payload_path.with_name("decoded_v61.pt")
        payload = json.loads(payload_path.read_text())
        graph = torch.load(graph_path, map_location="cpu", weights_only=False)
        degree_hist.update(graph_degree_hist(graph))
        fanout_hist.update(payload_fanouts(payload))
    return degree_hist, fanout_hist


def summarize(name: str, spec: dict, ref_degree: Counter, ref_fanout: Counter) -> dict:
    tokenizer = load_tokenizer(spec["config"])
    root = spec["root"]
    reports, degree_hist, fanout_hist, signatures = [], Counter(), Counter(), []
    for index in range(32):
        attempt = root / "attempts" / f"attempt_{index:04d}"
        report = json.loads((attempt / "report.json").read_text())
        reports.append(report)
        if not report.get("token_decode_valid"):
            continue
        sequence = torch.load(attempt / "tokens.pt", map_location="cpu", weights_only=False)
        payload, _ = tokenizer.parse_tokens(sequence)
        try:
            graph = tokenizer.decode(sequence)
        except ValueError:
            # R3/R4 intentionally cannot strict-decode. For distribution-only
            # diagnostics, project their representation-native payload without
            # repairing missing assignments or pin identities.
            graph = decode_v61(
                payload,
                net_id=int(tokenizer.net_id),
                boundary_stub_id=int(tokenizer.boundary_stub_id),
                cell_to_label=tokenizer.cell_to_label,
            )
        degree_hist.update(graph_degree_hist(graph))
        fanout_hist.update(payload_fanouts(payload))
        signatures.append(graph_signature(graph))

    def rate(field: str) -> float:
        return sum(bool(row.get(field)) for row in reports) / len(reports)

    demand_total = sum(int(row.get("demand_count") or 0) for row in reports)
    pin_complete = sum(
        bool(row.get("demand_table_valid"))
        and row.get("pin_slot_identity_encoded", True) is not False
        for row in reports
    ) / len(reports)
    budget_encoded = name != "R2 No per-source budget"
    return {
        "variant": name,
        "attempt_count": len(reports),
        "token_valid_rate": rate("token_decode_valid"),
        "section_complete_rate": rate("section_complete"),
        "pin_complete_rate": pin_complete,
        "load_coverage_rate": rate("source_load_full_coverage"),
        "demand_once_rate": rate("demand_exactly_once"),
        "budget_encoded": budget_encoded,
        "budget_violation_count": (
            sum(int(row.get("source_budget_violation") or 0) for row in reports)
            if budget_encoded else None
        ),
        "budget_violation_per_demand": (
            sum(int(row.get("source_budget_violation") or 0) for row in reports) / demand_total
            if budget_encoded and demand_total else None
        ),
        "same_net_reuse_count": sum(int(row.get("same_cell_same_net_reuse") or 0) for row in reports),
        "same_net_reuse_per_demand": (
            sum(int(row.get("same_cell_same_net_reuse") or 0) for row in reports) / demand_total
            if demand_total else 0.0
        ),
        "raw_ir_rate": rate("verify_only_export_pass"),
        "yosys_check_rate": rate("yosys_valid"),
        "degree_tv": tv(degree_hist, ref_degree),
        "fanout_tv": tv(fanout_hist, ref_fanout),
        "distribution_graph_count": len(signatures),
        "distribution_coverage_rate": len(signatures) / len(reports),
        "unique_ratio": len(set(signatures)) / len(signatures) if signatures else None,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ref_degree, ref_fanout = reference_metrics()
    rows = [summarize(name, spec, ref_degree, ref_fanout) for name, spec in RUNS.items()]
    (OUT / "metrics.json").write_text(json.dumps({
        "status": "complete",
        "scope": "checkpoint-6000, attempts 0-31, no repair, R2 basic grammar without future feasibility",
        "reference": "source-clean GC_FULL test, V6.1 oracle projection, n=2048",
        "definitions": {
            "pin_complete_rate": "required pin-demand table valid and pin-slot identity encoded",
            "raw_ir_rate": "verify_only_export_pass rate",
            "degree_tv": "pooled decoded V6.1 graph degree histogram TV",
            "fanout_tv": "pooled Source-Net source-load fanout histogram TV",
            "unique_ratio": "decoded graph labeled-edge signature unique ratio",
            "distribution_denominator": "token-valid representation-native graphs; coverage reported separately",
            "r3_r4_distribution": "diagnostic projection only; no missing topology/pin repair",
        },
        "rows": rows,
    }, indent=2) + "\n")
    with (OUT / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    headers = [
        "Variant", "Removed info", "Token valid ↑",
        "Semantic coverage ↑<br>(Pin ID / Assignment)", "Dead-end ↓",
        "Same-net reuse / demand ↓", "Raw recovery ↑<br>(Raw IR / Yosys)",
        "Dist. cov. ↑", "Degree TV ↓", "Fanout TV ↓", "Unique(valid) ↑",
        "Main failure",
    ]
    lines = [
        "# 消融实验表1：V6.1 R0–R4 checkpoint-6000 aligned n=32", "",
        "口径：attempt 0–31、no repair；R2 使用无 future-feasibility solver 的 basic grammar；分布 reference 为 source-clean GC_FULL test 的 V6.1 oracle projection（n=2048）。",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    removed = {
        "R0 Full V6.1": ("none", "success"),
        "R1 No boundary identity": ("boundary source identity", "same-net reuse"),
        "R2 No per-source budget": ("source capacity", "budget-free dead-end"),
        "R3 No full-load assignment": (
            "source-to-demand assignment", "missing full-load assignment"
        ),
        "R4 Cell-level demand": ("Liberty pin-slot identity", "missing pin identity"),
    }
    for row in rows:
        removed_info, main_failure = removed[row["variant"]]
        lines.append("| " + " | ".join([
            row["variant"], removed_info, f'{row["token_valid_rate"]:.3f}',
            f'{row["pin_complete_rate"]:.3f} / {row["load_coverage_rate"]:.3f}',
            f'{1.0 - row["token_valid_rate"]:.3f}',
            f'{row["same_net_reuse_per_demand"]:.4f}',
            f'{row["raw_ir_rate"]:.3f} / {row["yosys_check_rate"]:.3f}',
            f'{row["distribution_coverage_rate"]:.3f}',
            f'{row["degree_tv"]:.4f}', f'{row["fanout_tv"]:.4f}',
            f'{row["unique_ratio"]:.3f}', main_failure,
        ]) + " |")
    lines.extend([
        "",
        "注：R3/R4 的 Degree/Fanout TV 是 representation-native diagnostic projection，",
        "不修复缺失的 assignment 或 pin identity。Unique(valid) 以 token-valid 图为分母。",
    ])
    (OUT / "metrics.md").write_text("\n".join(lines) + "\n")
    print(OUT / "metrics.md")


if __name__ == "__main__":
    main()
