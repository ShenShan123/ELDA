"""Fixed CPU-capable runtime/capacity follow-up; original artifacts stay read-only.

Use the paper Llama architecture, tokenizer and reference CSM. Loss-head
checkpointing saves memory without shortening context or changing targets.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import io
import json
import math
import os
import random
import resource
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.utils.checkpoint import checkpoint
from transformers import LlamaConfig, LlamaForCausalLM, LogitsProcessorList

import gru_endpoint_pilot as pilot
from audit_frozen import HERE, HF, REPO, complete, read, sha, write, write_csv, w1
from correct_evaluation_views import NATIVE, RAW, degree_vector, kernel_mean, train_sigma2
from evaluate_gru_pilot import feature_summary
from gru_extended_marginals import functions, LEGACY

ROOT = HERE / "run_20261027_p1_capacity"
SMALL = ROOT / "small"
PROFILE = ROOT / "profile"
WEIGHTS = REPO.parent / "ELDA_HF/checkpoints/ELDA/model.ckpt"
SEED = 20261027


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp, value)
    tmp.replace(path)


def status(base, stage, **kw):
    atomic_json(base / "STATUS.json", {"stage": stage, "updated_utc": stamp(), **kw})


def config(small=True):
    return LlamaConfig(vocab_size=32994, hidden_size=160 if small else 768,
        intermediate_size=640 if small else 3072, num_hidden_layers=7 if small else 12,
        num_attention_heads=5 if small else 12, num_key_value_heads=5 if small else 12,
        max_position_embeddings=24576, rms_norm_eps=1e-5, attention_dropout=0.,
        bos_token_id=0, eos_token_id=1, pad_token_id=2, tie_word_embeddings=False,
        attn_implementation="sdpa")


def setup(cores):
    os.sched_setaffinity(0, set(cores))
    torch.set_num_threads(len(cores))
    torch.set_num_interop_threads(1)


def load_full():
    obj = torch.load(WEIGHTS, weights_only=False, map_location="cpu")
    model = LlamaForCausalLM(config(False))
    model.load_state_dict({k.removeprefix("model.model."): v for k, v in obj["state_dict"].items()}, strict=True)
    return model.eval()


def loss_for_sequence(model, seq, training=False):
    """Exact full-sequence mean CE, with 256-position loss-head rematerialization."""
    x = seq.to(torch.long).reshape(1, -1)
    h = model.model(input_ids=x[:, :-1], use_cache=False).last_hidden_state
    total = h.new_zeros(())
    count = x.shape[1] - 1
    for a in range(0, count, 256):
        targets = x[:, a + 1:min(a + 256, count) + 1].reshape(-1)
        def chunk(z, y):
            return torch.nn.functional.cross_entropy(model.lm_head(z).reshape(-1, 32994), y, reduction="sum") / count
        if training:
            total = total + checkpoint(chunk, h[:, a:a + 256], targets, use_reentrant=False)
        else:
            total = total + chunk(h[:, a:a + 256], targets)
    return total


@torch.inference_mode()
def validate(model, sequences):
    model.eval()
    total, count = 0., 0
    for s in sequences:
        n = len(s) - 1
        total += float(loss_for_sequence(model, s)) * n
        count += n
    return {"validation_NLL": total / count, "validation_target_tokens": count, "validation_objects": len(sequences)}


def freeze():
    assert not (ROOT / "frozen_protocol.json").exists(), "Use the existing frozen protocol; never overwrite it"
    torch.set_num_threads(2)
    tok, _ = pilot.runtime()
    assert (len(tok), tok.sos, tok.eos, tok.pad) == (32994, 0, 1, 2)
    small = LlamaForCausalLM(config())
    count = sum(p.numel() for p in small.parameters())
    assert count == 13427680
    old = read(pilot.OUT / "frozen_protocol.json")
    train_list = pilot.DATA / "train_source_clean.pre_strict_no_cross_duplicate.txt"
    val_list = pilot.DATA / "val_source_clean.pre_strict_no_cross_duplicate.txt"
    paths = train_list.read_text().splitlines()
    assert len(paths) == 171192 and not set(paths) & set(old["validation_paths"])
    random.Random(SEED).shuffle(paths)
    # Full historical training population, fixed permutation; not the GRU20k subset.
    requests = []
    bins = (("small", 3, 63), ("medium", 80, 95), ("large", 112, 151))
    for name, lo, hi in bins:
        eligible = []
        for i in range(1024):
            r = read(HF / f"attempts/ELDA/attempts/attempt_{i:04d}/report.json")
            if lo <= r["cell_count"] <= hi:
                eligible.append({"archive_attempt": i, "seed": 20260629 + i,
                    "archived_cells": r["cell_count"], "archived_length": r["sequence_length"]})
        for r in eligible[:10]:
            requests.append({"request": len(requests), "archived_size_stratum": name, **r})
    assert len(requests) == 30
    cores = sorted(os.sched_getaffinity(0))
    source_files = [Path(__file__), HERE / "elda_p1_capacity_evaluate.py", Path(pilot.__file__), HERE / "audit_frozen.py",
        HERE / "correct_evaluation_views.py", HERE / "evaluate_gru_pilot.py",
        HERE / "gru_extended_marginals.py", HERE / "gru_sd_extended.py", LEGACY,
        REPO / "elda/models/seq_models.py", REPO / "elda/datamodules/data/circuit_source_net_tokenizer.py",
        REPO / "elda/datamodules/data/circuit_source_net_schema.py", WEIGHTS,
        train_list, val_list, pilot.DATA / "meta.pre_strict_no_cross_duplicate.pt", pilot.DATA / "mapping_v61.txt",
        pilot.LIB, pilot.OUT / "frozen_protocol.json", pilot.OUT / "tokens.pt", pilot.OUT / "tokenization_audit.json",
        HERE / "run_20261025/evaluation_corrections/calibration.json",
        HERE / "run_20261025/evaluation_corrections/native_training_calibration.jsonl",
        NATIVE / "native_v61_reference_rows_dedup11390.jsonl",
        RAW / "reference_dedup11392.jsonl", RAW / "generated_g2pt_labeled_e25_best.jsonl",
        RAW / "train_source_clean_graph_profiles.jsonl"]
    source_files += [Path(p) for p in old["source_sha256"] if Path(p) not in source_files]
    for i in range(256):
        for m in ("ELDA", "FrequencySampler"):
            d = HF / f"attempts/{m}/attempts/attempt_{i:04d}"
            source_files += [d / "report.json"]
            if (d / "payload.json").exists():
                source_files += [d / "payload.json", d / "decoded_graph.pt"]
    protocol = {"created_utc": stamp(), "study": "P1 runtime decomposition and one fixed ELDA-small capacity probe",
        "main_checkpoint_and_original_results_unchanged": True,
        "hardware": {"device": "cpu", "GPU_available": torch.cuda.is_available(), "CPU": __import__("platform").processor(),
            "cpuinfo_model": next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
            "profile_affinity": cores[:8], "training_affinity": cores[8:16], "sampling_cores": cores[16:24],
            "precision": "float32 inference/training; frozen checkpoint stores bf16 weights", "torch": torch.__version__},
        "model": {"small_parameters": count, "paper_G2PT_reported_parameters": 13450000,
            "relative_parameter_gap_percent": 100 * (count / 13450000 - 1),
            "full_parameters": 163944192, "family": "Llama causal LM, untied embeddings, standard full causal self-attention",
            "small_config": config().to_dict(), "full_config": config(False).to_dict()},
        "data": {"lineage": "Full171192-object historical ELDA training population, fixed seed permutation; historical train/test exact duplicates removed from evaluation reference",
            "training_order": paths, "validation_paths": old["validation_paths"],
            "validation": "Same64 label-blind real validation objects as GRU follow-up, full token sequences",
            "targets": "All next-token targets including EOS; no CSM mask in training, no truncation or TBPTT",
            "preparation": "Tokenize the first16000 objects in the fixed full-population permutation; failures stop the run, no replacement"},
        "training": {"seed": SEED, "max_updates": 2000, "microbatch": 1, "gradient_accumulation": 8,
            "full_sequences_planned": 16000, "threads": 8, "optimizer": "AdamW", "learning_rate": 6e-5,
            "betas": [.9, .95], "weight_decay": .1, "gradient_clip": 1.,
            "scheduler": "Same relative cosine/warmup rule:20 update warmup,1800 schedule steps, minimum factor0.1",
            "validation_every_updates": 100, "checkpoint_every_updates": 25,
            "checkpoint_selection": "Minimum token-weighted validation NLL including initial validation; no test selection",
            "wall_budget_hours": 36, "wall_stop": "At first completed optimizer update after36h including validation; validate and retain completed exposure",
            "loss": "Per-circuit mean unmasked CE, averaged over8 full circuits/update; loss-head rematerialization chunk256 preserves full attention and all targets",
            "convergence": "Report curves/exposure and budget limit; do not claim matched full-model exposure or convergence"},
        "generation": {"attempts": 256, "seeds": "20260629+index", "top_k": 20, "temperature": 1.,
            "max_length": 24576, "batch_size": 1, "prefix": "SOS only", "mask_mode": "reference", "KV_cache": True,
            "timeout_seconds": 1800, "no_retry": True, "no_repair": True, "no_replacement": True},
        "profiling": {"requests": requests, "request_order": "Fixed archived size strata, first10 each; true new free generation, no target-size conditioning",
            "actual_size": "Record all actual fresh sizes/failures; archived strata need not equal fresh size bins",
            "batch_size": 1, "threads": 8, "process": "Fresh process/request; full model load and256-token warmup excluded from generation interval",
            "timing": "CPU perf_counter: full HF generate wall time, model forward hooks, unchanged CSM call wrapper; _advance/_allowed nested times; remaining wall residual",
            "memory": "Generation RSS sampled every10ms including model/Python/KV/CSM; startup-inclusive process ru_maxrss separately; GPU metrics null because unavailable",
            "instrumentation_check": "First request per archived stratum repeated once without timing wrappers; fixed RNG and exact token comparison; report wall-time ratios, no exclusion",
            "timeout_seconds": 3600, "reporting": "All30requests; actual-size and archived-stratum medians,IQR,min/max; completion/tokens/cells/sources/demands and bytes"},
        "evaluation": {"attempt_indices": list(range(256)), "all_attempt_denominators": True,
            "native": "Full vs small vs Frequency: all native-complete and equal common count in attempt order; unchanged11390 reference and training-derived native kernel",
            "metrics": ["degree MMD2", "node-count W1", "edge-count W1", "density W1", "component-count W1/refmean", "component-fraction W1", "LCC-ratio W1", "hA2 mean ratio", "native source-kind/fanout TV"],
            "G2PT": "Separate common undirected cell-connectivity projection for full/small/G2PT: retain all cell nodes0..138, retain direct cell-cell edges, clique-expand cell neighbors of every noncell incidence node; remove noncell nodes; no pin inference or repair",
            "projection_kernel": "Calibrate before new generation on same256 real training calibration objects, projected identically, all positive unordered-pair median squared L2; shared across methods",
            "common_view_limits": "Cell projection removes endpoint semantics and direction; cannot establish native completeness/functionality or eliminate training-budget confounds",
            "all_outcomes": "Retain all metrics even if small degrades; one training seed is exploratory"},
        "limitations": ["No accessible GPU; GPU memory/overhead remain unmeasured, not zero.",
            "Small starts from scratch with bounded CPU budget; full checkpoint has preceding training history and substantially greater data exposure.",
            "Validation is a64-object subset; capacity matching does not match optimization, context history, implementation, or representation.",
            "P1 uses current hashed reference CSM and CPU float32, so it is not a remeasurement on the original GPU execution stack.",
            "Separate affinity masks reduce interference but share a physical host; costs are descriptive for tested requests only."],
        "sources_sha256": {str(p): sha(p) for p in source_files}}
    write(ROOT / "frozen_protocol.json", protocol)
    write(SMALL / "config.json", config().to_dict())
    write(PROFILE / "requests.json", requests)
    status(ROOT, "protocol_frozen", small_parameters=count, GPU_available=False)
    print({"parameters": count, "requests": len(requests)}, flush=True)


def check():
    p = read(ROOT / "frozen_protocol.json")
    assert all(sha(f) == h for f, h in p["sources_sha256"].items()), "Frozen source changed"
    return p


def prepare():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing
    p = check()
    if (SMALL / "tokens.pt").exists():
        assert sha(SMALL / "tokens.pt") == read(SMALL / "tokenization_audit.json")["cache_sha256"]
        return
    paths = p["data"]["training_order"][:16000]
    results = {}
    with ProcessPoolExecutor(max_workers=12, mp_context=multiprocessing.get_context("spawn")) as pool:
        fs = [pool.submit(pilot.tokenize_one, path) for path in paths]
        for i, future in enumerate(as_completed(fs), 1):
            r = future.result()
            results[r["path"]] = r
            if i % 500 == 0:
                status(SMALL, "tokenizing", completed=i, planned=len(paths))
                print({"tokenized": i}, flush=True)
    failures = [r for r in results.values() if "error" in r]
    write(SMALL / "tokenization_failures.json", failures)
    assert not failures, "Retain tokenization failures; no replacement"
    old = torch.load(pilot.OUT / "tokens.pt", weights_only=False, map_location="cpu")
    assert len(old["val"]) == 64
    tensors = [torch.frombuffer(bytearray(results[path]["sequence_bytes"]), dtype=torch.int32).clone() for path in paths]
    torch.save({"train": tensors, "val": old["val"]}, SMALL / "tokens.pt")
    write(SMALL / "tokenization_audit.json", {"cache_sha256": sha(SMALL / "tokens.pt"), "train_objects": len(paths),
        "train_target_tokens": sum(len(s) - 1 for s in tensors), "validation_objects": 64,
        "validation_target_tokens": sum(len(s) - 1 for s in old["val"]),
        "training_sources_sha256": {path: results[path]["source_sha256"] for path in paths},
        "sequence_lengths": [len(s) for s in tensors], "failures": 0})
    status(SMALL, "tokens_ready", train_objects=len(paths))


def lr_factor(step):
    if step < 20:
        return step / 20
    return .1 + .9 * .5 * (1 + math.cos(math.pi * min(1., (step - 20) / (1800 - 20))))


def save_torch(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def train():
    p = check()
    setup(p["hardware"]["training_affinity"])
    torch.manual_seed(SEED)
    cache = torch.load(SMALL / "tokens.pt", weights_only=False, map_location="cpu")
    assert sha(SMALL / "tokens.pt") == read(SMALL / "tokenization_audit.json")["cache_sha256"]
    model = LlamaForCausalLM(config())
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, betas=(.9, .95), weight_decay=.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    trace, tokens, start_step, consumed_seconds = [], 0, 0, 0.
    if (SMALL / "last.pt").exists():
        s = torch.load(SMALL / "last.pt", map_location="cpu", weights_only=False)
        assert s["protocol_sha256"] == sha(ROOT / "frozen_protocol.json")
        model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"]); scheduler.load_state_dict(s["scheduler"])
        torch.set_rng_state(s["torch_rng"])
        start_step, tokens, consumed_seconds, trace = s["step"], s["targets_seen"], s["seconds"], s["trace"]
    begin = time.perf_counter()
    best = min((r["validation_NLL"] for r in trace), default=float("inf"))
    best_step = min(trace, key=lambda r: r["validation_NLL"])["step"] if trace else 0
    def elapsed(): return consumed_seconds + time.perf_counter() - begin
    def assess(step, loss=None):
        nonlocal best, best_step
        r = {"step": step, "targets_seen": tokens, "circuits_seen": step * 8,
            "seconds": elapsed(), "learning_rate": opt.param_groups[0]["lr"], "training_loss": loss,
            **validate(model, cache["val"])}
        r["seconds"] = elapsed()
        trace.append(r)
        atomic_json(SMALL / "training_trace.json", trace)
        if r["validation_NLL"] < best:
            best, best_step = r["validation_NLL"], step
            save_torch(SMALL / "best.pt", {"model": model.state_dict(), "step": step,
                "targets_seen": tokens, "circuits_seen": step * 8, "validation": r,
                "protocol_sha256": sha(ROOT / "frozen_protocol.json")})
        print(r, flush=True)
    def snapshot(step):
        save_torch(SMALL / "last.pt", {"model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(), "torch_rng": torch.get_rng_state(), "step": step,
            "targets_seen": tokens, "circuits_seen": step * 8, "seconds": elapsed(), "trace": trace,
            "protocol_sha256": sha(ROOT / "frozen_protocol.json")})
    if not trace:
        assess(0); snapshot(0)
    stop = "maximum_updates"
    step = start_step
    for step in range(start_step + 1, 2001):
        model.train(); opt.zero_grad(set_to_none=True)
        losses = []
        for j in range(8):
            seq = cache["train"][(step - 1) * 8 + j]
            loss = loss_for_sequence(model, seq, True)
            assert bool(torch.isfinite(loss))
            (loss / 8).backward()
            tokens += len(seq) - 1
            losses.append(float(loss.detach()))
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step(); scheduler.step()
        if step % 100 == 0:
            assess(step, float(np.mean(losses)))
        if step % 25 == 0:
            snapshot(step)
        status(SMALL, "training", step=step, max_updates=2000, targets_seen=tokens,
            circuits_seen=step * 8, best_step=best_step, best_validation_NLL=best,
            elapsed_seconds=elapsed(), last_training_loss=float(np.mean(losses)), gradient_norm=norm,
            estimated_remaining_training_hours=(elapsed() / step * (2000 - step)) / 3600)
        if elapsed() >= 36 * 3600:
            stop = "fixed_wall_budget"
            if trace[-1]["step"] != step: assess(step, float(np.mean(losses)))
            snapshot(step)
            break
    snapshot(step)
    selected = torch.load(SMALL / "best.pt", weights_only=False, map_location="cpu")
    write(SMALL / "training_complete.json", {"created_utc": stamp(), "stop_reason": stop,
        "terminal_step": step, "terminal_targets_seen": tokens, "terminal_circuits_seen": step * 8,
        "selected_step": best_step, "selected_targets_seen": selected["targets_seen"],
        "selected_circuits_seen": selected["circuits_seen"], "selected_validation_NLL": best,
        "seconds": elapsed(), "checkpoint_sha256": sha(SMALL / "best.pt"), "parameter_count": 13427680,
        "protocol_sha256": sha(ROOT / "frozen_protocol.json")})
    status(SMALL, "training_complete", selected_step=best_step, terminal_step=step)


def safety(tok):
    tree = ast.parse((REPO / "elda/models/seq_models.py").read_text())
    body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SafeGenerationLogits"]
    from transformers import LogitsProcessor
    ns = {"torch": torch, "LogitsProcessor": LogitsProcessor}
    exec(compile(ast.Module(body=body, type_ignores=[]), "SafeGenerationLogits", "exec"), ns)
    return ns["SafeGenerationLogits"](tok)


class RSSMonitor:
    def __init__(self):
        self.process = psutil.Process()
        self.baseline = self.peak = self.process.memory_info().rss
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
    def run(self):
        while not self.stop_event.wait(.01):
            self.peak = max(self.peak, self.process.memory_info().rss)
    def __enter__(self):
        self.thread.start(); return self
    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop_event.set(); self.thread.join()


def export_audit(sequence, directory, row):
    """Unchanged strict exporter and Yosys flow, timed outside generation."""
    tok, _ = pilot.runtime()
    row.update(tok.audit_tokens(sequence))
    row["native_complete"] = complete(row)
    row.setdefault("strict_pass", False); row.setdefault("yosys_valid", False)
    if not row["native_complete"]:
        if not row.get("failure_stage"): row["failure_stage"] = "incomplete_or_invalid"
        return
    from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict
    from tools.export_assembled_graph_netlist import parse_liberty_pin_specs, run_yosys_flow
    from tools.validate_exported_netlist_structure import validate_verilog
    payload, _ = tok.parse_tokens(sequence)
    write(directory / "payload.json", payload)
    graph = tok.decode(sequence)
    torch.save(graph, directory / "decoded_graph.pt")
    feature = functions()["graph_feature_payload"](graph)
    row.update(native_graph_node_count=feature["node_count"], native_graph_edge_count=feature["edge_count"])
    liberty = parse_liberty_pin_specs(pilot.LIB)
    records, drivers, loads, summary, multi = build_strict_records(graph, net_id=tok.net_id,
        boundary_stub_id=tok.boundary_stub_id, label_to_cell=tok.label_to_cell,
        liberty=liberty, multidriver_policy="error")
    name = "elda_resource_followup"
    netlist = directory / "candidate.verify_only.v"
    emit_strict(records, drivers, loads, output_path=netlist, module_name=name, liberty=liberty, multidriver_policy="error")
    structural = validate_verilog(netlist, module_name=name, liberty_path=pilot.LIB, generated_gate_count=len(records))
    row.update(strict_summary=summary, structural=structural)
    row["strict_pass"] = bool(not multi and summary.get("strict_missing_required_input_pins", 0) == 0
        and summary.get("strict_missing_min_output_count", 0) == 0
        and summary.get("deterministic_split_count", 0) == 0 and not structural.get("hard_failure", False)
        and structural.get("same_net_reused_within_cell_count", 0) == 0)
    if row["strict_pass"]:
        y = run_yosys_flow(verilog_path=netlist, module_name=name, output_dir=directory,
            liberty_path=pilot.LIB, yosys_bin="/opt/OpenROAD/oss-cad-suite/bin/yosys")
        row["yosys"] = y
        row["yosys_valid"] = bool(y.get("yosys_read_verilog_pass") and y.get("yosys_check_pass") and y.get("yosys_synth_pass"))
    if not row["strict_pass"]: row["failure_stage"] = "strict_export"
    elif not row["yosys_valid"]: row["failure_stage"] = "yosys"


def timeout_handler(*args):
    raise TimeoutError("Fixed request timeout; no retry/replacement")


def generate_one(index, profiling=False, instrument=True):
    import signal
    p = read(ROOT / "frozen_protocol.json")
    if profiling:
        setup(p["hardware"]["profile_affinity"])
        request = p["profiling"]["requests"][index]
        directory = PROFILE / ("requests" if instrument else "uninstrumented") / f"request_{index:03d}"
        seed, budget = request["seed"], 3600
        model = load_full()
        checkpoint_hash = p["sources_sha256"][str(WEIGHTS)]
    else:
        core = p["hardware"]["sampling_cores"][index % 8]
        setup([core])
        directory = SMALL / "attempts" / f"attempt_{index:04d}"
        seed, budget, request = 20260629 + index, 1800, {}
        selected = read(SMALL / "training_complete.json")
        checkpoint_hash = selected["checkpoint_sha256"]
        assert sha(SMALL / "best.pt") == checkpoint_hash
        model = LlamaForCausalLM(config())
        model.load_state_dict(torch.load(SMALL / "best.pt", map_location="cpu", weights_only=False)["model"])
        model.eval()
    directory.mkdir(parents=True, exist_ok=True)
    assert not (directory / "report.json").exists(), "A completed request cannot be rerun"
    tok, Grammar = pilot.runtime()
    # Exclude cold initialization; do not condition the generated circuit on a trace.
    with torch.inference_mode():
        model.generate(torch.tensor([[tok.sos]]), max_new_tokens=256, min_new_tokens=256,
            do_sample=False, pad_token_id=tok.pad, eos_token_id=tok.eos)
    meters = Counter()
    class TimedGrammar(Grammar):
        def _advance(self, *a, **kw):
            t = time.perf_counter()
            try: return super()._advance(*a, **kw)
            finally: meters["CSM_state_update_seconds"] += time.perf_counter() - t
        def _allowed(self, *a, **kw):
            t = time.perf_counter()
            try: return super()._allowed(*a, **kw)
            finally: meters["CSM_allowed_choices_seconds"] += time.perf_counter() - t
        def __call__(self, *a, **kw):
            t = time.perf_counter()
            try: return super().__call__(*a, **kw)
            finally:
                meters["CSM_call_seconds"] += time.perf_counter() - t
                meters["CSM_calls"] += 1
    active_class = TimedGrammar if instrument else Grammar
    row = {"attempt": index, "seed": seed, **request, "device": "cpu", "dtype": "float32",
        "checkpoint_sha256": checkpoint_hash, "protocol_sha256": sha(ROOT / "frozen_protocol.json"),
        "token_decode_valid": False, "native_complete": False, "strict_pass": False, "yosys_valid": False,
        "instrumented": instrument, "GPU_peak_allocated_bytes": None, "GPU_peak_reserved_bytes": None,
        "GPU_metrics_reason": "No accessible GPU", "no_retry": True, "no_repair": True, "failure_stage": ""}
    start_forward = [0.]
    def before(*args): start_forward[0] = time.perf_counter()
    def after(*args):
        meters["model_forward_seconds"] += time.perf_counter() - start_forward[0]
        meters["model_forward_calls"] += 1
    handles = [model.register_forward_pre_hook(before), model.register_forward_hook(after)] if instrument else []
    torch.manual_seed(seed)
    seq = torch.tensor([tok.sos])
    # Store the actual last input even if HF generation raises a timeout/dead end.
    class LastPrefix:
        def __call__(self, ids, scores):
            nonlocal seq
            seq = ids[0].detach().cpu().clone()
            return scores
    start = time.perf_counter()
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, budget)
    try:
        with RSSMonitor() as mem, torch.inference_mode():
            t = time.perf_counter()
            grammar = active_class(tok, 1, "cpu", mask_mode="reference")
            meters["CSM_init_seconds"] = time.perf_counter() - t
            result = model.generate(torch.tensor([[tok.sos]]), do_sample=True, top_k=20, top_p=1., temperature=1.,
                max_length=24576, use_cache=True, logits_processor=LogitsProcessorList([LastPrefix(), grammar, safety(tok)]),
                pad_token_id=tok.pad, eos_token_id=tok.eos)
            seq = result[0].cpu()
    except Exception as exc:
        row.update(error=repr(exc), failure_stage="timeout" if isinstance(exc, TimeoutError) else "generation")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        row["generation_seconds"] = time.perf_counter() - start
        for h in handles: h.remove()
    row.update(sequence_length=len(seq), generated_tokens=max(len(seq) - 1, 0), EOS_terminated=bool(seq[-1] == tok.eos),
        CPU_generation_baseline_RSS_bytes=mem.baseline, CPU_generation_sampled_peak_RSS_bytes=mem.peak,
        CPU_process_lifetime_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        **meters)
    if instrument:
        row["CSM_total_seconds"] = meters["CSM_init_seconds"] + meters["CSM_call_seconds"]
        row["other_generation_seconds"] = row["generation_seconds"] - meters["model_forward_seconds"] - row["CSM_total_seconds"]
    torch.save(seq, directory / "tokens.pt")
    t = time.perf_counter()
    try: export_audit(seq, directory, row)
    except Exception as exc: row.update(export_error=repr(exc), failure_stage="export_audit")
    row["export_audit_seconds"] = time.perf_counter() - t
    write(directory / "report.json", row)
    print({k: row.get(k) for k in ("attempt", "generation_seconds", "model_forward_seconds", "CSM_total_seconds", "sequence_length", "cell_count", "yosys_valid", "failure_stage")}, flush=True)
    return row


def profile():
    check()
    for i in range(30):
        d = PROFILE / "requests" / f"request_{i:03d}"
        if not (d / "report.json").exists():
            status(PROFILE, "profiling", completed=i, planned=30)
            subprocess.run([sys.executable, __file__, "profile_one", "--index", str(i)], check=True)
        if i in (0, 10, 20) and not (PROFILE / "uninstrumented" / f"request_{i:03d}/report.json").exists():
            subprocess.run([sys.executable, __file__, "plain_one", "--index", str(i)], check=True)
    summarize_profile()


def summarize_profile():
    reports = [read(PROFILE / f"requests/request_{i:03d}/report.json") for i in range(30)]
    keys = ["generation_seconds", "model_forward_seconds", "CSM_total_seconds", "CSM_state_update_seconds",
        "CSM_allowed_choices_seconds", "other_generation_seconds", "CPU_generation_sampled_peak_RSS_bytes",
        "CPU_process_lifetime_peak_RSS_bytes", "generated_tokens", "cell_count", "demand_count", "source_count"]
    table = []
    group_specs = [("archived_size_stratum", label, [r for r in reports if r["archived_size_stratum"] == label])
        for label in ("small", "medium", "large")]
    for label, lo, hi in (("3-63", 3, 63), ("64-79", 64, 79), ("80-95", 80, 95),
                          ("96-111", 96, 111), ("112-151", 112, 151)):
        rs = [r for r in reports if r.get("cell_count") is not None and lo <= r["cell_count"] <= hi]
        if rs: group_specs.append(("actual_cell_count", label, rs))
    for grouping, label, rs in group_specs:
        row = {"grouping": grouping, "stratum": label, "attempts": len(rs),
            "native_complete": sum(complete(r) for r in rs), "strict_yosys": sum(r["strict_pass"] and r["yosys_valid"] for r in rs)}
        for k in keys:
            values = [r[k] for r in rs if r.get(k) is not None]
            for suffix, q in (("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("max", 1)):
                row[f"{k}_{suffix}"] = float(np.quantile(values, q)) if values else None
        table.append(row)
    controls = []
    for i in (0, 10, 20):
        plain = read(PROFILE / f"uninstrumented/request_{i:03d}/report.json")
        prof = reports[i]
        a = torch.load(PROFILE / f"requests/request_{i:03d}/tokens.pt", weights_only=True)
        b = torch.load(PROFILE / f"uninstrumented/request_{i:03d}/tokens.pt", weights_only=True)
        controls.append({"request": i, "exact_token_match": torch.equal(a, b),
            "instrumented_over_plain_wall_ratio": prof["generation_seconds"] / plain["generation_seconds"]})
    write(PROFILE / "all_requests.json", reports)
    # Different reports can have different optional error/audit fields.
    cols = list(dict.fromkeys(k for r in reports for k in r))
    write_csv(PROFILE / "all_requests.csv", [{k: r.get(k) for k in cols} for r in reports])
    write_csv(PROFILE / "summary.csv", table)
    write(PROFILE / "instrumentation_checks.json", controls)
    status(PROFILE, "complete", requests=30, GPU_metrics_available=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "prepare", "train", "profile", "profile_one", "plain_one", "sample_one"))
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if args.action in ("profile_one", "plain_one", "sample_one"):
        generate_one(args.index, profiling=args.action != "sample_one", instrument=args.action != "plain_one")
    else:
        globals()[args.action]()
