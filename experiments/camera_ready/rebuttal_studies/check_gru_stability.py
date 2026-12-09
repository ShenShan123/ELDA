"""Post-hoc sampling sensitivity of frozen GRU pilot; no fitting or generation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from audit_frozen import HERE, HF, complete, payload_feature, read, sha, write, write_csv
from correct_evaluation_views import NATIVE, degree_vector, kernel_mean, mmd2
from evaluate_gru_pilot import feature_summary


PILOT = HERE / "run_20261027_gru_pilot"
OUT = PILOT / "sampling_stability"
METHODS = ("ELDA", "FrequencySampler", "GRU_SD")
SEED, REPS, SUBSETS = 20261028, 5000, 1000


def kernel(x, y, sigma2):
    distance = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T
    return np.exp(-np.maximum(distance, 0) / (2 * sigma2))


def statistic(weights, within, cross, reference_mean):
    return reference_mean + np.einsum("bi,ij,bj->b", weights, within, weights, optimize=True) - 2 * weights @ cross


def run():
    OUT.mkdir(exist_ok=True)
    sources = [Path(__file__), PILOT / "summary.csv", PILOT / "training_trace.json",
               PILOT / "training_complete.json", PILOT / "evaluation_protocol.json",
               HERE / "correct_evaluation_views.py", HERE / "evaluate_gru_pilot.py",
               NATIVE / "native_v61_reference_rows_dedup11390.jsonl",
               HERE / "run_20261025/evaluation_corrections/calibration.json"]
    fs, attempts = {}, {}
    for method in METHODS:
        fs[method], attempts[method] = [], []
        for index in range(128):
            directory = (PILOT if method == "GRU_SD" else HF / "attempts" / method) / "attempts" / f"attempt_{index:04d}"
            report = directory / "report.json"
            sources.append(report)
            if complete(read(report)):
                payload = directory / "payload.json"
                sources.append(payload)
                fs[method].append(payload_feature(read(payload)))
                attempts[method].append(index)
    n = min(map(len, fs.values()))
    assert n == 117
    protocol = {"analysis": "Post-hoc sensitivity using existing first128 attempts; no new samples or checkpoint selection",
                "common_completed_n": n, "prefix_n": [32, 64, 96, n], "bootstrap_replicates": REPS,
                "seed": SEED, "finite_pool_subsets": SUBSETS,
                "bootstrap": "Independently resample each method's first117 native-complete outputs with replacement; fixed reference and training-derived kernel",
                "interval": "Marginal percentile95% conditional descriptive intervals, unadjusted for multiple contrasts; not a posterior ranking probability or architecture effect",
                "subset_sensitivity": "Independently choose117 without replacement from each observed complete pool; finite-pool sensitivity, not new generation or a confidence interval",
                "excluded_uncertainty": "Training seeds, model capacity/training exposure, reference-population sampling, historical decoder version and failure conditioning",
                "sources_sha256": {str(p): sha(p) for p in sources}}
    if (OUT / "protocol.json").exists():
        assert read(OUT / "protocol.json") == protocol
    else:
        write(OUT / "protocol.json", protocol)
    reference = [json.loads(line)["feature"] for line in (NATIVE / "native_v61_reference_rows_dedup11390.jsonl").read_text().splitlines()]
    x = np.stack([degree_vector(f) for f in reference])
    sigma2 = read(HERE / "run_20261025/evaluation_corrections/calibration.json")["native_sigma2"]
    reference_mean = kernel_mean(x, x, sigma2)
    rng = np.random.default_rng(SEED)
    summaries, prefixes, draws, subset_draws, checks = [], [], {}, {}, []
    for method in METHODS:
        full = np.stack([degree_vector(f) for f in fs[method]])
        y = full[:n]
        within = kernel(full, full, sigma2)
        cross = kernel(full, x, sigma2).mean(1)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=REPS).astype(float) / n
        values = statistic(weights, within[:n, :n], cross[:n], reference_mean)
        draws[method] = values
        direct = mmd2(x, y, sigma2, reference_mean)
        expected = next(r for r in read(PILOT / "evaluation_results.json")["summary"] if r["method"] == method)["equal_n_degree_MMD2"]
        assert abs(direct - expected) < 1e-12
        for index in range(5):
            repeated = np.repeat(np.arange(n), np.rint(weights[index] * n).astype(int))
            independent = mmd2(x, y[repeated], sigma2, reference_mean)
            checks.append(abs(float(values[index]) - independent))
        row = {"method": method, "native_complete_of128": len(full),
               **feature_summary(fs[method][:n], reference, sigma2, x, reference_mean),
               "conditional_bootstrap_degree_MMD2_low": float(np.quantile(values, .025)),
               "conditional_bootstrap_degree_MMD2_high": float(np.quantile(values, .975))}
        # Diagonal-free sensitivity; reference contribution is identical across methods.
        reference_u = (reference_mean * len(x) - 1) / (len(x) - 1)
        row["unbiased_degree_MMD2"] = float(reference_u + (within[:n, :n].sum() - np.trace(within[:n, :n])) / (n * (n - 1)) - 2 * cross[:n].mean())
        summaries.append(row)
        for size in protocol["prefix_n"]:
            prefixes.append({"method": method, "common_completed_n": size,
                             **feature_summary(fs[method][:size], reference, sigma2, x, reference_mean)})
        subsets = np.zeros((SUBSETS, len(full)))
        for index in range(SUBSETS):
            subsets[index, rng.choice(len(full), n, replace=False)] = 1 / n
        subset_draws[method] = statistic(subsets, within, cross, reference_mean)
    differences = []
    for other in ("GRU_SD", "FrequencySampler"):
        delta = draws["ELDA"] - draws[other]
        subset_delta = subset_draws["ELDA"] - subset_draws[other]
        e = next(r for r in summaries if r["method"] == "ELDA")
        o = next(r for r in summaries if r["method"] == other)
        differences.append({"contrast": f"ELDA minus {other}", "common_completed_n": n,
                            "point_degree_MMD2_difference": e["degree_MMD2"] - o["degree_MMD2"],
                            "conditional_percentile95_low": float(np.quantile(delta, .025)),
                            "conditional_percentile95_high": float(np.quantile(delta, .975)),
                            "bootstrap_negative_fraction_descriptive": float(np.mean(delta < 0)),
                            "finite_pool_subset_difference_min": float(subset_delta.min()),
                            "finite_pool_subset_difference_max": float(subset_delta.max()),
                            "finite_pool_subset_negative_fraction_descriptive": float(np.mean(subset_delta < 0))})
    trace = read(PILOT / "training_trace.json")
    final, previous = trace[-1], trace[-2]
    training = {"parameters": read(PILOT / "training_complete.json")["parameter_count"],
                "steps": final["step"], "distinct_training_objects_seen": final["distinct_training_objects_seen"],
                "training_tokens_seen": final["training_tokens_seen"],
                "final_validation_NLL": final["validation_NLL"],
                "last250_validation_NLL_relative_decrease": (previous["validation_NLL"] - final["validation_NLL"]) / previous["validation_NLL"],
                "last500_validation_NLL_relative_decrease": (trace[-3]["validation_NLL"] - final["validation_NLL"]) / trace[-3]["validation_NLL"],
                "best_step_at_budget_endpoint": min(trace, key=lambda r: r["validation_NLL"])["step"] == final["step"],
                "assessment": "Validation loss still declines materially; convergence not established. Sampling uncertainty checks cannot establish training adequacy."}
    assert max(checks) < 1e-12
    assert all(sha(path) == h for path, h in protocol["sources_sha256"].items())
    write_csv(OUT / "equal_n_metrics.csv", summaries)
    write_csv(OUT / "prefix_sensitivity.csv", prefixes)
    write_csv(OUT / "contrasts.csv", differences)
    write(OUT / "training_adequacy.json", training)
    write(OUT / "results.json", {"summary": summaries, "contrasts": differences, "training": training,
                                 "protocol_sha256": sha(OUT / "protocol.json")})
    np.savez_compressed(OUT / "resampling_values.npz", **{f"bootstrap_{m}": v for m, v in draws.items()},
                        **{f"subset_{m}": v for m, v in subset_draws.items()})
    write(OUT / "audit.json", {"passed": True, "original_equal_n_metrics_reproduced": True,
                              "direct_resampling_checks": len(checks), "max_direct_error": max(checks),
                              "source_hashes_unchanged": True, "no_training_or_generation": True})
    print(json.dumps({"training": training, "contrasts": differences}, indent=2))


if __name__ == "__main__":
    run()
