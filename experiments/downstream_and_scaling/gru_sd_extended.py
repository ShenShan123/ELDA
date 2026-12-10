"""Three-seed, validation-selected extension of the frozen GRU-SD pilot.

ELDA, pilot results and candidate artifacts remain read-only. All planned
attempts, seeds and failures are retained. No test-based stopping or tuning.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import multiprocessing
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

import gru_endpoint_pilot as pilot
from audit_frozen import HERE, HF, complete, payload_feature, read, sha, write, write_csv
from correct_evaluation_views import NATIVE, degree_vector, kernel_mean, mmd2
from evaluate_gru_pilot import feature_summary


OUT = HERE / "run_20261027_gru_extended"
PILOT = HERE / "run_20261027_gru_pilot"
SEEDS = (20261027, 20261028, 20261029)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def seed_root(seed):
    return OUT / f"seed_{seed}"


def status(stage, **details):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": stamp(), **details})


def freeze():
    old = pilot.source_check()
    assert read(PILOT / "expanded_training_cpu_preflight.json")["records"][-1]["threads"] == 4
    sources = [Path(__file__), Path(pilot.__file__), HERE / "evaluate_gru_pilot.py",
               HERE / "audit_frozen.py", HERE / "correct_evaluation_views.py",
               PILOT / "frozen_protocol.json", PILOT / "tokens.pt", PILOT / "tokenization_audit.json",
               PILOT / "expanded_training_cpu_preflight.json",
               HERE / "run_20261025/evaluation_corrections/calibration.json",
               NATIVE / "native_v61_reference_rows_dedup11390.jsonl"]
    sources.extend(Path(p) for p in old["source_sha256"] if Path(p) not in sources)
    for method in ("ELDA", "FrequencySampler"):
        for i in range(256):
            directory = HF / "attempts" / method / "attempts" / f"attempt_{i:04d}"
            sources.append(directory / "report.json")
            if (directory / "payload.json").exists():
                sources.append(directory / "payload.json")
    p = {"study": "Validation-selected three-seed GRU-SD extension after a short pilot, with all outcomes retained",
         "ELDA_unchanged": True, "pilot_unchanged": True, "seeds": list(SEEDS),
         "architecture": old["architecture"], "parameter_count": old["parameter_count"],
         "vocabulary": old["vocabulary"], "tokenizer": old["tokenizer"],
         "data": "Exact same20k available training and64 validation token sequences as pilot; no test profiles",
         "training": {"max_updates": 16000, "min_updates_before_early_stop": 8000,
                      "minimum_distinct_objects_before_early_stop": 1000,
                      "batch_size": 4, "chunk_length": 256, "threads_per_seed": 4,
                      "optimizer": "AdamW", "initial_learning_rate": .001, "weight_decay": .01,
                      "gradient_clip_norm": 1., "validation_interval": 500,
                      "scheduler": "ReduceLROnPlateau on validation NLL, factor0.5, patience2, threshold0.005 relative, minimum1e-5",
                      "early_stop": "After minimum updates/object coverage, stop after5 validation checks without a relative0.5% improvement over the significant-best NLL",
                      "checkpoint_selection": "Lowest exact validation NLL among all recorded checkpoints; not generated metrics",
                      "training_loss": "Full unmasked vocabulary next-token cross entropy; ignorePAD, includeEOS",
                      "hidden": "TBPTT carried within circuit, detached between updates; reset at next circuit",
                      "resume": "Only exact saved validation-boundary training state; no reinitialization or seed replacement"},
         "generation": {**old["generation"], "attempts_per_seed": 256, "total_attempts": 768,
                        "attempt_indices": list(range(256)), "all_models_selected_before_any_generation": True,
                        "workers": 24},
         "evaluation": {"controls": "First256 archived attempts per ELDA/Frequency; three GRU seeds each256attempts",
                        "reference": "All11390 pre-audit-training-lineage-deduplicated native objects",
                        "kernel": "Unchanged training-derived native bandwidth, same normalized degree histograms, biased Gaussian MMD2",
                        "metrics": ["all-attempt native/strict/Yosys", "degree MMD2", "reference-mean component-count W1", "W1(C/N)", "LCC-ratio W1", "size diagnostics"],
                        "equal_n": "First common minimum native-complete count across both controls and all three GRU seeds, in attempt order",
                        "reporting": "All seed results and mean/SD; no best seed; retain original all-complete metrics too",
                        "uncertainty": "5000 independent generated-output bootstrap replicates per method; hierarchical resample3GRU seeds then within-seed outputs for mean per-seed MMD contrast, fixed reference/kernel; marginal95% exploratory intervals",
                        "convergence_diagnostic": "Report terminal500/1000-step validation loss change and budget/early-stop status, without guaranteeing convergence"},
         "limitations": ["ELDA remains archived and capacity/training exposure unmatched.",
                         "Current reference CSM vs historical archived execution; GRU-only300s generation timeout.",
                         "Three training seeds improve robustness but do not fully characterize seed uncertainty.",
                         "Follow-up after observing pilot; not a pre-existing published endpoint-complete method or GraphRNN reproduction.",
                         "Conditional output/bootstrap comparisons are not architecture causal effects or reviewer score probabilities."],
         "sources_sha256": {str(path): sha(path) for path in sources}}
    OUT.mkdir(exist_ok=True)
    if (OUT / "frozen_protocol.json").exists():
        assert {k: v for k, v in read(OUT / "frozen_protocol.json").items() if k != "created_utc"} == p
    else:
        write(OUT / "frozen_protocol.json", {**p, "created_utc": stamp()})
    for seed in SEEDS:
        directory = seed_root(seed)
        directory.mkdir(exist_ok=True)
        per_seed = {**old, "training": {**old["training"], "seed": seed, "updates": 16000, "validation_interval": 500},
                    "generation": {**old["generation"], "attempts": 256},
                    "extended_protocol_sha256": sha(OUT / "frozen_protocol.json")}
        if (directory / "frozen_protocol.json").exists():
            assert read(directory / "frozen_protocol.json") == per_seed
        else:
            write(directory / "frozen_protocol.json", per_seed)
    status("protocol_frozen", seeds=list(SEEDS), max_updates_per_seed=16000, total_generation_attempts=768)
    print({"protocol": str(OUT / "frozen_protocol.json")}, flush=True)


def check_sources():
    p = read(OUT / "frozen_protocol.json")
    for path, digest in p["sources_sha256"].items():
        assert sha(path) == digest, path
    return p


def train(seed):
    p = check_sources()
    directory, cfg = seed_root(seed), p["training"]
    if (directory / "training_complete.json").exists():
        result = read(directory / "training_complete.json")
        assert sha(directory / "best.pt") == result["checkpoint_sha256"]
        return
    torch.set_num_threads(cfg["threads_per_seed"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    cache = torch.load(PILOT / "tokens.pt", weights_only=False, map_location="cpu")
    trainseq, valseq = cache["train"], cache["val"]
    assert len(trainseq) == 20000 and len(valseq) == 64
    tok, _ = pilot.runtime()
    assert len(tok) == p["vocabulary"] and tok.pin_names == p["tokenizer"]["pins"]
    pad, batch, chunk = tok.pad, cfg["batch_size"], cfg["chunk_length"]
    model = pilot.GRULM(len(tok), pad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["initial_learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2, threshold=.005, threshold_mode="rel", min_lr=1e-5)
    rng = random.Random(seed)
    order = list(range(len(trainseq)))
    rng.shuffle(order)
    cursor, active, positions, hidden = 0, [None] * batch, [0] * batch, None
    seen, tokens_seen, trace = set(), 0, []
    significant_best, stall, best, best_step, start_step, accumulated = math.inf, 0, math.inf, 0, 0, 0.
    if (directory / "last.pt").exists():
        state = torch.load(directory / "last.pt", weights_only=False, map_location="cpu")
        assert state["protocol_sha256"] == sha(OUT / "frozen_protocol.json")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        cursor, active, positions, hidden = (state[k] for k in ("cursor", "active", "positions", "hidden"))
        seen, tokens_seen, trace = set(state["seen"]), state["tokens_seen"], state["trace"]
        significant_best, stall, best, best_step = (state[k] for k in ("significant_best", "stall", "best", "best_step"))
        start_step, accumulated = state["step"], state["elapsed_seconds"]
        order = state["order"]
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
    begin = time.monotonic()
    if not trace:
        initial = pilot.validation(model, valseq, pad)
        best = significant_best = initial["validation_NLL"]
        trace.append({"step": 0, "training_tokens_seen": 0, "distinct_training_objects_seen": 0, **initial})
        torch.save({"model": model.state_dict(), "step": 0, "validation": initial,
                    "protocol_sha256": sha(OUT / "frozen_protocol.json")}, directory / "best.pt")
        write(directory / "training_trace.json", trace)
    stop_reason, loss_sum, loss_tokens = "max_updates", 0., 0
    for step in range(start_step + 1, cfg["max_updates"] + 1):
        reset = torch.zeros(batch, dtype=torch.bool)
        for i in range(batch):
            if active[i] is None or positions[i] >= len(trainseq[active[i]]) - 1:
                if cursor == len(order):
                    rng.shuffle(order)
                    cursor = 0
                active[i], positions[i], reset[i] = order[cursor], 0, True
                cursor += 1
                seen.add(active[i])
        if hidden is not None:
            hidden = hidden.detach() * (~reset)[None, :, None]
        x = torch.full((batch, chunk), pad, dtype=torch.long)
        y = torch.full_like(x, pad)
        for i, index in enumerate(active):
            sequence, offset = trainseq[index], positions[i]
            length = min(chunk, len(sequence) - 1 - offset)
            x[i, :length], y[i, :length] = sequence[offset:offset + length], sequence[offset + 1:offset + length + 1]
            positions[i] += length
        model.train()
        scores, hidden = model(x, hidden)
        loss = torch.nn.functional.cross_entropy(scores.reshape(-1, scores.shape[-1]), y.reshape(-1), ignore_index=pad)
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"])
        optimizer.step()
        tokens = int((y != pad).sum())
        tokens_seen += tokens
        loss_sum += float(loss.detach()) * tokens
        loss_tokens += tokens
        if step % 100 == 0:
            write(directory / "STATUS.json", {"stage": "training", "step": step, "planned_max": cfg["max_updates"],
                  "updated_utc": stamp(), "distinct_training_objects_seen": len(seen), "training_tokens_seen": tokens_seen,
                  "last_validation_step": trace[-1]["step"], "best_step": best_step, "best_validation_NLL": best,
                  "elapsed_seconds": accumulated + time.monotonic() - begin})
        if step % cfg["validation_interval"]:
            continue
        result = pilot.validation(model, valseq, pad)
        scheduler.step(result["validation_NLL"])
        if result["validation_NLL"] < best:
            best, best_step = result["validation_NLL"], step
            torch.save({"model": model.state_dict(), "step": step, "validation": result,
                        "protocol_sha256": sha(OUT / "frozen_protocol.json")}, directory / "best.pt")
        if result["validation_NLL"] < significant_best * (1 - .005):
            significant_best, stall = result["validation_NLL"], 0
        else:
            stall += 1
        entry = {"step": step, "training_NLL_since_validation": loss_sum / loss_tokens,
                 "training_tokens_seen": tokens_seen, "distinct_training_objects_seen": len(seen),
                 "elapsed_seconds": accumulated + time.monotonic() - begin,
                 "learning_rate": optimizer.param_groups[0]["lr"], "checks_without_significant_improvement": stall, **result}
        trace.append(entry)
        loss_sum, loss_tokens = 0., 0
        write(directory / "training_trace.json", trace)
        early = (step >= cfg["min_updates_before_early_stop"] and len(seen) >= cfg["minimum_distinct_objects_before_early_stop"] and stall >= 5)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "step": step, "cursor": cursor, "active": active, "positions": positions, "hidden": hidden.detach(),
                 "seen": sorted(seen), "tokens_seen": tokens_seen, "trace": trace, "significant_best": significant_best,
                 "stall": stall, "best": best, "best_step": best_step, "order": order,
                 "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                 "elapsed_seconds": accumulated + time.monotonic() - begin, "protocol_sha256": sha(OUT / "frozen_protocol.json")}
        torch.save(state, directory / "last.tmp.pt")
        (directory / "last.tmp.pt").replace(directory / "last.pt")
        print({"seed": seed, **entry}, flush=True)
        if early:
            stop_reason = "validation_plateau_after_minimum_training_and_coverage"
            break
    # A resumed run saved exactly at the maximum update is still valid.
    final = trace[-1]
    result = {"seed": seed, "created_utc": stamp(), "completed_step": final["step"], "stop_reason": stop_reason,
              "best_step": best_step, "best_validation_NLL": best, "checkpoint_sha256": sha(directory / "best.pt"),
              "training_tokens_seen": tokens_seen, "distinct_training_objects_seen": len(seen),
              "parameter_count": sum(x.numel() for x in model.parameters()),
              "training_seconds": accumulated + time.monotonic() - begin, "initial_validation": trace[0],
              "last500_relative_validation_NLL_decrease": (trace[-2]["validation_NLL"] - final["validation_NLL"]) / trace[-2]["validation_NLL"],
              "last1000_relative_validation_NLL_decrease": (trace[-3]["validation_NLL"] - final["validation_NLL"]) / trace[-3]["validation_NLL"],
              "best_step_at_budget_endpoint": best_step == cfg["max_updates"], "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    write(directory / "training_complete.json", result)
    write(directory / "STATUS.json", {"stage": "training_complete", **result})
    print(result, flush=True)


def sample_one(task):
    seed, index = task
    pilot.OUT = seed_root(seed)
    return seed, pilot.sample_one(index)


def sample():
    p = check_sources()
    selected = {}
    for seed in SEEDS:
        directory = seed_root(seed)
        result = read(directory / "training_complete.json")
        assert sha(directory / "best.pt") == result["checkpoint_sha256"]
        selected[str(seed)] = result
    if not (OUT / "all_models_selected.json").exists():
        write(OUT / "all_models_selected.json", {"created_utc": stamp(), "models": selected,
              "protocol_sha256": sha(OUT / "frozen_protocol.json"), "no_generated_outcomes_used_for_selection": True})
    else:
        assert read(OUT / "all_models_selected.json")["models"] == selected
    tasks = [(seed, index) for seed in SEEDS for index in range(256)]
    reports = {seed: [] for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=p["generation"]["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(sample_one, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            seed, row = future.result()
            reports[seed].append(row)
            status("generating", completed=done, planned=768)
            if done % 16 == 0:
                print({"attempts_completed": done, "planned": 768}, flush=True)
    for seed in SEEDS:
        write(seed_root(seed) / "all_attempts.json", sorted(reports[seed], key=lambda r: r["attempt"]))
    write(OUT / "all_attempts_complete.json", {"created_utc": stamp(), "attempts": 768, "all_seeds_retained": True})


def gaussian(x, y, sigma2):
    d = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T
    return np.exp(-np.maximum(d, 0) / (2 * sigma2))


def evaluate():
    check_sources()
    assert read(OUT / "all_attempts_complete.json")["attempts"] == 768
    reference = [json.loads(line)["feature"] for line in (NATIVE / "native_v61_reference_rows_dedup11390.jsonl").read_text().splitlines()]
    x = np.stack([degree_vector(f) for f in reference])
    sigma2 = read(HERE / "run_20261025/evaluation_corrections/calibration.json")["native_sigma2"]
    kxx = kernel_mean(x, x, sigma2)
    features, details, sizes = {}, [], []
    method_dirs = {method: HF / "attempts" / method for method in ("ELDA", "FrequencySampler")}
    method_dirs.update({f"GRU_SD_{seed}": seed_root(seed) for seed in SEEDS})
    for method, base in method_dirs.items():
        fs = []
        for index in range(256):
            directory = base / "attempts" / f"attempt_{index:04d}"
            row = read(directory / "report.json")
            assert row["attempt"] == index
            native = complete(row)
            details.append({"method": method, "attempt": index, "native_complete": native,
                            "strict_yosys": bool(row.get("strict_pass") and row.get("yosys_valid")),
                            "EOS": row.get("EOS_terminated", row.get("EOS_validity", False)),
                            "sequence_length": row.get("sequence_length"), "failure_stage": row.get("failure_stage", "")})
            if native:
                payload = read(directory / "payload.json")
                fs.append(payload_feature(payload))
                sizes.append({"method": method, "attempt": index, "cells": len(payload["cells"]),
                              "demands": len(payload["demands"]), "sources": len(payload["sources"]),
                              "cell_types": len({r["cell_type"] for r in payload["cells"]})})
        features[method] = fs
    common = min(map(len, features.values()))
    assert common >= 2, "Insufficient common complete outputs; all attempts still retained"
    summaries, draws, checks = [], {}, []
    rng = np.random.default_rng(20261030)
    for method, fs in features.items():
        summary = feature_summary(fs, reference, sigma2, x, kxx)
        equal = feature_summary(fs[:common], reference, sigma2, x, kxx)
        part = [r for r in details if r["method"] == method]
        shape = [r for r in sizes if r["method"] == method]
        row = {"method": method, "attempts": 256, "native_complete": len(fs),
               "strict_yosys": sum(r["strict_yosys"] for r in part), **summary,
               **{f"equal_n_{k}": v for k, v in equal.items()},
               "cell_count_median": float(np.median([r["cells"] for r in shape])) if shape else None,
               "length_limit_hits": sum(r["sequence_length"] == 24576 for r in part)}
        summaries.append(row)
        y = np.stack([degree_vector(f) for f in fs[:common]])
        within, cross = gaussian(y, y, sigma2), gaussian(y, x, sigma2).mean(1)
        weights = rng.multinomial(common, np.full(common, 1 / common), size=5000).astype(float) / common
        values = kxx + np.einsum("bi,ij,bj->b", weights, within, weights, optimize=True) - 2 * weights @ cross
        draws[method] = values
        for j in range(3):
            indices = np.repeat(np.arange(common), np.rint(weights[j] * common).astype(int))
            checks.append(abs(float(values[j]) - mmd2(x, y[indices], sigma2, kxx)))
    # Mean per-seed MMD is the estimand; this is not pooled-mixture MMD.
    grunames = [f"GRU_SD_{seed}" for seed in SEEDS]
    seed_ids = rng.integers(0, 3, size=(5000, 3))
    hierarchy = np.zeros(5000)
    for j in range(3):
        replicate_ids = rng.integers(0, 5000, size=5000)
        for s, name in enumerate(grunames):
            selected = seed_ids[:, j] == s
            hierarchy[selected] += draws[name][replicate_ids[selected]] / 3
    contrasts = []
    point = {r["method"]: r["equal_n_degree_MMD2"] for r in summaries}
    for other in ("FrequencySampler", *grunames):
        delta = draws["ELDA"] - draws[other]
        contrasts.append({"contrast": f"ELDA minus {other}", "equal_completed_n": common,
                          "point_degree_MMD2_difference": point["ELDA"] - point[other],
                          "marginal_percentile95_low": float(np.quantile(delta, .025)),
                          "marginal_percentile95_high": float(np.quantile(delta, .975)),
                          "scope": "Output bootstrap, fixed trained models/reference/kernel; exploratory, not capacity controlled"})
    delta = draws["ELDA"] - hierarchy
    contrasts.append({"contrast": "ELDA minus mean_GRU_over_training_seeds", "equal_completed_n": common,
                      "point_degree_MMD2_difference": point["ELDA"] - float(np.mean([point[name] for name in grunames])),
                      "marginal_percentile95_low": float(np.quantile(delta, .025)),
                      "marginal_percentile95_high": float(np.quantile(delta, .975)),
                      "scope": "Hierarchical3seed+output bootstrap; ELDA checkpoint/reference/kernel fixed; exploratory, not capacity controlled"})
    aggregate = {}
    for key in ("native_complete", "strict_yosys", "degree_MMD2", "component_count_W1_refmean", "component_fraction_W1", "LCC_ratio_W1",
                "equal_n_degree_MMD2", "equal_n_component_count_W1_refmean", "equal_n_component_fraction_W1", "equal_n_LCC_ratio_W1"):
        values = [r[key] for r in summaries if r["method"] in grunames]
        aggregate[key] = {"mean": float(np.mean(values)), "training_seed_SD": float(np.std(values, ddof=1)), "values": values}
    assert max(checks) < 1e-12
    write_csv(OUT / "summary.csv", summaries)
    write_csv(OUT / "attempt_comparison.csv", details)
    write_csv(OUT / "size_diagnostics.csv", sizes)
    write_csv(OUT / "paired_metric_contrasts.csv", contrasts)
    # Despite historical filename these are independent output resamples, not paired circuits.
    write(OUT / "evaluation_results.json", {"summary": summaries, "GRU_training_seed_aggregate": aggregate,
          "contrasts": contrasts, "common_completed_n": common, "native_sigma2": sigma2, "reference_n": len(reference),
          "training": {str(seed): read(seed_root(seed) / "training_complete.json") for seed in SEEDS},
          "conditional_bootstrap_note": "Independent generated-output resampling, not circuit-paired inference; fixed reference, no capacity matching, no multiple-comparison correction",
          "direct_resampling_checks": len(checks), "maximum_check_error": max(checks),
          "protocol_sha256": sha(OUT / "frozen_protocol.json")})
    np.savez_compressed(OUT / "bootstrap_values.npz", **draws, hierarchy_mean_GRU=hierarchy)
    print(json.dumps({"summary": summaries, "contrasts": contrasts}, indent=2), flush=True)


def audit():
    p = check_sources()
    tok, _ = pilot.runtime()
    selected = read(OUT / "all_models_selected.json")
    selected_time = (OUT / "all_models_selected.json").stat().st_mtime_ns
    cache = torch.load(PILOT / "tokens.pt", weights_only=False, map_location="cpu")
    import hashlib
    sequence_hash = lambda sequence: hashlib.sha256(sequence.to(torch.int32).numpy().tobytes()).hexdigest()
    train_hashes = {sequence_hash(s) for s in cache["train"]}
    details = []
    for seed in SEEDS:
        base = seed_root(seed)
        trace = read(base / "training_trace.json")
        record = read(base / "training_complete.json")
        best = min(trace, key=lambda r: r["validation_NLL"])
        assert best["step"] == record["best_step"] and best["validation_NLL"] == record["best_validation_NLL"]
        assert sha(base / "best.pt") == record["checkpoint_sha256"] == selected["models"][str(seed)]["checkpoint_sha256"]
        native, strict, exact, uniques = 0, 0, 0, set()
        for index in range(256):
            directory = base / "attempts" / f"attempt_{index:04d}"
            report = read(directory / "report.json")
            assert report["attempt"] == index and report["seed"] == 20260629 + index
            assert report["checkpoint_sha256"] == record["checkpoint_sha256"]
            assert selected_time < (directory / "report.json").stat().st_mtime_ns
            sequence = torch.load(directory / "tokens.pt", weights_only=False, map_location="cpu")
            assert len(sequence) == report["sequence_length"] <= 24576
            assert bool(sequence[-1] == tok.eos) == report["EOS_terminated"]
            if complete(report):
                native += 1
                parsed, _ = tok.parse_tokens(sequence)
                assert parsed == read(directory / "payload.json")
                assert payload_feature(parsed) == read(directory / "feature.json")
                h = sequence_hash(sequence)
                exact += h in train_hashes
                uniques.add(h)
            if report["strict_pass"] and report["yosys_valid"]:
                strict += 1
                assert "ERROR:" not in (directory / "yosys_flow.log").read_text()
        details.append({"seed": seed, "attempts": 256, "native_complete": native, "strict_yosys": strict,
                        "unique_complete_serializations": len(uniques), "exact_training_serialization_matches": exact,
                        "best_checkpoint_matches_validation_minimum": True})
    results = read(OUT / "evaluation_results.json")
    assert results["maximum_check_error"] < 1e-12
    with np.load(OUT / "bootstrap_values.npz") as values:
        for row in results["contrasts"]:
            other = row["contrast"].replace("ELDA minus ", "")
            other = "hierarchy_mean_GRU" if other == "mean_GRU_over_training_seeds" else other
            interval = np.quantile(values["ELDA"] - values[other], [.025, .975])
            assert np.allclose(interval, [row["marginal_percentile95_low"], row["marginal_percentile95_high"]], atol=1e-15, rtol=0)
    check_sources()
    write(OUT / "independent_audit.json", {"passed": True, "seeds": details, "attempts": 768,
          "checkpoint_selection_and_all_model_freeze_before_generation": True,
          "all_original_sources_and_archived_candidates_unchanged": True,
          "bootstrap_intervals_recomputed_from_saved_draws": True,
          "scope": "Exact serialization matches do not establish isomorphism or functional novelty; audit is a separate reparse, not an external replication"})


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    results = read(OUT / "evaluation_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for seed in SEEDS:
        trace = read(seed_root(seed) / "training_trace.json")
        axes[0].plot([r["step"] for r in trace], [r["validation_NLL"] for r in trace], label=f"Seed {seed}")
    axes[0].set(yscale="log", xlabel="Training updates", ylabel="Validation token NLL", title="Validation-only checkpoint selection")
    axes[0].legend(fontsize=8)
    summary = results["summary"]
    labels = ["ELDA", "Frequency", "GRU seed 1", "GRU seed 2", "GRU seed 3"]
    vals = [r["equal_n_degree_MMD2"] for r in summary]
    axes[1].bar(labels, vals, color=["#2274A5", "#999999", "#E9A23B", "#E9A23B", "#E9A23B"])
    axes[1].set(ylabel="Degree MMD squared (lower is better)", title=f"Common n={results['common_completed_n']}; fixed kernel")
    axes[1].tick_params(axis="x", rotation=25)
    fig.suptitle("GRU-SD extension: three training seeds; unequal model capacities", fontsize=11)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"gru_extended.{suffix}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def pipeline():
    p = check_sources()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", MPLCONFIGDIR="/tmp/elda_rebuttal_mpl")
    handles, processes = [], []
    status("training", seeds=list(SEEDS), max_updates_per_seed=16000)
    try:
        for seed in SEEDS:
            handle = (seed_root(seed) / "training.log").open("a")
            handles.append(handle)
            command = [sys.executable, "-u", str(Path(__file__)), "train", "--seed", str(seed)]
            processes.append((seed, subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)))
        while any(process.poll() is None for _, process in processes):
            failures = [(seed, process.returncode) for seed, process in processes if process.poll() not in (None, 0)]
            if failures:
                raise RuntimeError(f"Training process failed, original outputs retained: {failures}")
            time.sleep(3)
        assert all(process.returncode == 0 for _, process in processes)
    finally:
        for handle in handles:
            handle.close()
    for action in ("sample", "evaluate", "audit", "plot"):
        status(action)
        with (OUT / f"{action}.log").open("a") as handle:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__)), action], env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            status("failed", action=action, returncode=result.returncode)
            raise RuntimeError(f"{action} failed; inspect retained log")
    status("complete", training_seeds=3, attempts=768, independent_audit_passed=True,
           original_protocol_sha256=sha(OUT / "frozen_protocol.json"))
    print(read(OUT / "STATUS.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "train", "sample", "evaluate", "audit", "plot", "pipeline"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.action == "train":
        assert args.seed is not None
        train(args.seed)
    else:
        globals()[args.action]()
