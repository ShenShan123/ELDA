"""Finish independent audits and source-linked tables after the fixed pipeline."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from audit_frozen import HERE, read, sha, write
from gru_sd_extended import OUT, SEEDS, check_sources, stamp


def tables():
    results = read(OUT / "evaluation_results.json")
    supplemental = read(OUT / "native_additional_marginals.json")["rows"]
    names = {"ELDA": "ELDA (archived)", "FrequencySampler": "Frequency (archived)",
             **{f"GRU_SD_{s}": f"GRU-SD (seed {i + 1})" for i, s in enumerate(SEEDS)}}
    first = [r"\begin{tabular}{lrrrrrr}", r"\hline",
             r"Method & Native $n$ & Strict/Yosys & Degree MMD$^2$ & Count $W_1$ & $W_1(C/N)$ & LCC $W_1$ \\", r"\hline"]
    second = [r"\begin{tabular}{lrrrrr}", r"\hline",
              r"Method & Fanout TV & Density $W_1$ & $h_{A^2}$ ratio & Nodes $W_1$ & Edges $W_1$ \\", r"\hline"]
    for row in results["summary"]:
        method = row["method"]
        first.append(f"{names[method]} & {row['native_complete']} & {row['strict_yosys']} & "
                     + " & ".join(f"{row[k]:.5f}" for k in ("equal_n_degree_MMD2", "equal_n_component_count_W1_refmean", "equal_n_component_fraction_W1", "equal_n_LCC_ratio_W1")) + r" \\")
        extra = next(r for r in supplemental if r["method"] == method and r["population"] == "equal_complete_n")
        second.append(names[method] + " & " + " & ".join(f"{extra[k]:.5f}" for k in (
            "exact_source_kind_demand_fanout_TV", "edge_density_W1", "type_mixing_hA2_mean_ratio_target1", "node_count_W1", "edge_count_W1")) + r" \\")
    for rows in (first, second):
        rows.extend([r"\hline", r"\end{tabular}"])
    note = (f"% All methods: first256 attempts. Distribution uses first{results['common_completed_n']} native-complete objects in attempt order.\n"
            "% Same11390 reference, native graph view and fixed training-derived kernel. No retry/repair/replacement.\n"
            "% Counts use all256 attempts; native n shows all complete outputs, not the equal distribution count.\n"
            "% Three GRU training seeds; ELDA/Frequency are archived. Capacity/training exposure are unmatched.\n"
            "% hA2 ratio targets1; all distances/TV lower is better. Source fanout counts internal demands.\n")
    for name, rows in (("learned_endpoint_extended.tex", first), ("learned_endpoint_extended_marginals.tex", second)):
        value = note + "\n".join(rows) + "\n"
        assert value.count(r"\begin{") == value.count(r"\end{")
        (OUT / name).write_text(value)
    write(OUT / "table_provenance.json", {"sources_sha256": {str(p): sha(p) for p in (
          OUT / "evaluation_results.json", OUT / "native_additional_marginals.json", OUT / "frozen_protocol.json")},
          "renderer_sha256": sha(Path(__file__)), "latex_compiled": False, "numeric_format": "5decimal values from source JSON, all seeds retained"})


def main():
    deadline = time.monotonic() + 8 * 3600
    while True:
        obj = read(OUT / "STATUS.json")
        if obj["stage"] == "complete":
            break
        if obj["stage"] == "failed":
            write(OUT / "delivery_STATUS.json", {"stage": "blocked_by_failed_pipeline", "pipeline": obj})
            return
        if time.monotonic() > deadline:
            raise TimeoutError("Fixed8h delivery-monitor deadline; no experiment budget or results changed")
        time.sleep(3)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MPLCONFIGDIR="/tmp/elda_rebuttal_mpl")
    for stage, script, args in (("training_reconstruction", "audit_gru_extended_training.py", []),
                                 ("all_native_marginals", "gru_extended_marginals.py", ["run"])):
        write(OUT / "delivery_STATUS.json", {"stage": stage, "updated_utc": stamp()})
        with (OUT / f"{stage}.log").open("w") as handle:
            result = subprocess.run([sys.executable, "-u", str(HERE / script), *args], env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            write(OUT / "delivery_STATUS.json", {"stage": "failed", "action": stage, "returncode": result.returncode})
            raise RuntimeError(f"Delivery step failed: {stage}")
    assert read(OUT / "training_audit_plan.json")["auditor_sha256"] == sha(HERE / "audit_gru_extended_training.py")
    assert read(OUT / "independent_audit.json")["passed"]
    assert read(OUT / "training_independent_audit.json")["passed"]
    assert read(OUT / "marginal_supplement_audit.json")["passed"]
    check_sources()
    tables()
    write(OUT / "delivery_checks.json", {"passed": True, "training_and_generation_pipeline_complete": True,
          "three_training_seeds_and_all768_attempts_retained": True,
          "all_attempt_reparse_and_saved_bootstrap_audit": True,
          "training_sampler_coverage_and_validation_selection_reconstructed": True,
          "original_and_supplementary_native_metrics_reported": True,
          "original_ELDA_and_pilot_sources_unchanged": True, "latex_compiled": False,
          "finisher_sha256": sha(Path(__file__)), "created_utc": stamp()})
    write(OUT / "delivery_STATUS.json", {"stage": "complete", "updated_utc": stamp(), "passed": True})
    print(json.dumps(read(OUT / "delivery_checks.json")), flush=True)


if __name__ == "__main__":
    main()
