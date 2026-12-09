"""Fixed first128-attempt comparison and independent bookkeeping for GRU-SD pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_frozen import HERE, HF, complete, payload_feature, read, sha, w1, write, write_csv
from correct_evaluation_views import NATIVE, degree_vector, kernel_mean, mmd2
from gru_endpoint_pilot import OUT, now

CORRECTED = HERE / "run_20261025/evaluation_corrections"


def freeze():
    files = [OUT / "frozen_protocol.json", CORRECTED / "calibration.json",
             NATIVE / "native_v61_reference_rows_dedup11390.jsonl",
             HERE / "correct_evaluation_views.py", HERE / "audit_frozen.py", Path(__file__)]
    for method in ("ELDA", "FrequencySampler"):
        for index in range(128):
            root = HF / "attempts" / method / "attempts" / f"attempt_{index:04d}"
            files.append(root / "report.json")
            if (root / "payload.json").exists():
                files.append(root / "payload.json")
    obj = {"attempt_indices": list(range(128)), "methods": ["ELDA", "FrequencySampler", "GRU_SD"],
        "native_reference": "All11390 historical-train-lineage-deduplicated reference objects, unchanged",
        "kernel": "Unchanged training-derived native sigma2, normalized degree histograms, biased Gaussian MMD2",
        "all_attempt_metrics": ["native completeness", "strict/Yosys", "EOS", "generation length and elapsed time"],
        "distribution": "All native-complete objects with denominators; additionally first common number of completed objects in attempt order",
        "memorization": "Exact serialized token matches to available training subset; not functional or isomorphism novelty",
        "selection": "No attempt selection by favorable quality; no seed/pool selection; no new ELDA attempts",
        "scope": "Preliminary, one GRU training seed; unequal capacity/data/training budgets and a GRU-only300s timeout",
        "source_sha256": {str(p): sha(p) for p in files}}
    path = OUT / "evaluation_protocol.json"
    if path.exists():
        assert {k: v for k, v in read(path).items() if k != "created_utc"} == obj
    else:
        write(path, {**obj, "created_utc": now()})


def feature_summary(features, reference, sigma2, reference_matrix, reference_kernel):
    if not features:
        return {"distribution_n": 0, "degree_MMD2": None, "component_count_W1_refmean": None,
                "component_fraction_W1": None, "LCC_ratio_W1": None}
    rc = [r["component_count"] for r in reference]
    return {"distribution_n": len(features),
        "degree_MMD2": mmd2(reference_matrix, np.stack([degree_vector(r) for r in features]), sigma2, reference_kernel),
        "component_count_W1_refmean": w1(rc, [r["component_count"] for r in features]) / max(np.mean(rc), 1.),
        "component_fraction_W1": w1([r["component_count"] / r["node_count"] for r in reference],
                                    [r["component_count"] / r["node_count"] for r in features]),
        "LCC_ratio_W1": w1([r["lcc_ratio"] for r in reference], [r["lcc_ratio"] for r in features])}


def evaluate():
    from gru_endpoint_pilot import source_check
    source_check()
    protocol = read(OUT / "evaluation_protocol.json")
    assert all(sha(p) == value for p, value in protocol["source_sha256"].items())
    all_gru = read(OUT / "all_attempts.json")
    assert [r["attempt"] for r in all_gru] == list(range(128))
    reference = [json.loads(line)["feature"] for line in (NATIVE / "native_v61_reference_rows_dedup11390.jsonl").read_text().splitlines()]
    sigma2 = read(CORRECTED / "calibration.json")["native_sigma2"]
    x = np.stack([degree_vector(f) for f in reference])
    kxx = kernel_mean(x, x, sigma2)
    features, reports = {}, {}
    details = []
    for method in protocol["methods"]:
        rows, fs = [], []
        for index in range(128):
            directory = (OUT if method == "GRU_SD" else HF / "attempts" / method) / "attempts" / f"attempt_{index:04d}"
            row = read(directory / "report.json")
            assert row["attempt"] == index
            native = complete(row)
            if method == "GRU_SD":
                assert native == row["native_complete"]
            if native:
                payload = read(directory / "payload.json")
                fs.append(payload_feature(payload))
            rows.append(row)
            details.append({"method": method, "attempt": index, "native_complete": native,
                "strict_yosys": bool(row.get("strict_pass") and row.get("yosys_valid")),
                "failure": row.get("failure_stage", ""), "length": row.get("sequence_length", 0),
                "generation_seconds": row.get("seconds", row.get("generation_seconds", 0))})
        features[method], reports[method] = fs, rows
    minimum = min(len(fs) for fs in features.values())
    summaries = []
    for method in protocol["methods"]:
        part = [r for r in details if r["method"] == method]
        full = feature_summary(features[method], reference, sigma2, x, kxx)
        common = feature_summary(features[method][:minimum], reference, sigma2, x, kxx)
        summaries.append({"method": method, "attempts": 128, "native_complete": len(features[method]),
            "strict_yosys": sum(r["strict_yosys"] for r in part), "native_completion_rate": len(features[method]) / 128,
            **full, "equal_completed_n": minimum, "equal_n_degree_MMD2": common["degree_MMD2"],
            "median_sequence_tokens": float(np.median([r["length"] for r in part])),
            "median_generation_seconds": float(np.median([r["generation_seconds"] for r in part])),
            "failure_counts": json.dumps(dict(Counter(r["failure"] or "success" for r in part)), sort_keys=True)})
    write_csv(OUT / "attempt_comparison.csv", details)
    write_csv(OUT / "summary.csv", summaries)
    write(OUT / "evaluation_results.json", {"summary": summaries, "native_sigma2": sigma2, "reference_n": len(reference),
          "training": read(OUT / "training_complete.json"), "evaluation_protocol_sha256": sha(OUT / "evaluation_protocol.json")})
    print(json.dumps(summaries, indent=2))


def audit():
    import torch
    from gru_endpoint_pilot import runtime, source_check
    p = source_check()
    tok, _ = runtime()
    protocol = read(OUT / "evaluation_protocol.json")
    assert all(sha(f) == h for f, h in protocol["source_sha256"].items())
    trace = read(OUT / "training_trace.json")
    training = read(OUT / "training_complete.json")
    assert [r["step"] for r in trace] == list(range(0, 2001, 250))
    best = min(trace, key=lambda r: r["validation_NLL"])
    assert best["step"] == training["best_step"] and best["validation_NLL"] == training["best_validation_NLL"]
    assert sha(OUT / "best.pt") == training["checkpoint_sha256"]
    cache = torch.load(OUT / "tokens.pt", weights_only=False, map_location="cpu")
    seq_hash = lambda sequence: hashlib.sha256(sequence.to(torch.int32).numpy().tobytes()).hexdigest()
    train_hashes = {seq_hash(s) for s in cache["train"]}
    assert len(cache["train"]) == 20000 and len(cache["val"]) == 64
    assert not set(p["train_paths"]) & set(p["validation_paths"])
    del cache
    native, strict, exact_matches, unique = 0, 0, 0, set()
    for index in range(128):
        directory = OUT / "attempts" / f"attempt_{index:04d}"
        report = read(directory / "report.json")
        assert report["attempt"] == index and report["seed"] == 20260629 + index
        assert report["checkpoint_sha256"] == training["checkpoint_sha256"]
        sequence = torch.load(directory / "tokens.pt", weights_only=False, map_location="cpu")
        assert len(sequence) == report["sequence_length"] <= 24576
        assert bool(int(sequence[-1]) == tok.eos) == report["EOS_terminated"]
        result = tok.audit_tokens(sequence)
        if "token_decode_valid" in result:
            for key in ("token_decode_valid", "EOS_validity", "source_load_full_coverage", "demand_exactly_once"):
                assert bool(result.get(key)) == bool(report.get(key)), (index, key)
        if complete(report):
            native += 1
            payload, _ = tok.parse_tokens(sequence)
            assert payload_feature(payload) == read(directory / "feature.json")
            h = seq_hash(sequence)
            exact_matches += int(h in train_hashes)
            unique.add(h)
        if report["strict_pass"] and report["yosys_valid"]:
            strict += 1
            log = (directory / "yosys_flow.log").read_text()
            assert "ERROR:" not in log
    assert (OUT / "training_complete.json").stat().st_mtime_ns < min((OUT / "attempts" / f"attempt_{i:04d}" / "report.json").stat().st_mtime_ns for i in range(128))
    record = {"passed": True, "attempts": 128, "native_complete": native, "strict_yosys": strict,
        "exact_serialized_training_matches": exact_matches, "unique_completed_serializations": len(unique),
        "training_choice_matches_validation_minimum": True, "source_hashes_unchanged": True,
        "training_tokens_seen": training["training_tokens_seen"], "distinct_training_objects_seen": training["distinct_training_objects_seen"],
        "scope": "Exact serialization matches are not isomorphism or functional novelty; archived controls not independently rerun",
        "auditor_sha256": sha(Path(__file__))}
    write(OUT / "independent_audit.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "evaluate", "audit"))
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate, "audit": audit}[args.action]()
