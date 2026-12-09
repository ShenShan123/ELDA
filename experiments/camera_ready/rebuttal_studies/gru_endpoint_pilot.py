"""Small learned endpoint-complete baseline; ELDA and archived attempts stay frozen."""
from __future__ import annotations

import argparse
import ast
import datetime
import io
import json
import math
import multiprocessing
import random
import signal
import subprocess
import sys
import time
import types
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
from torch import nn

from audit_frozen import HERE, HF, REPO, read, sha, write, write_csv

OUT = HERE / "run_20261027_gru_pilot"
DATA = REPO.parent / "data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD"
LIB = Path("/opt/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib")
_RUNTIME = None


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status(stage, **kw):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **kw})


def runtime():
    """Load the original tokenizer/CSM without initializing the Lightning training stack."""
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    sys.path.insert(0, str(REPO))
    for name, rel in (("elda", "elda"), ("elda.datamodules", "elda/datamodules"),
                      ("elda.datamodules.data", "elda/datamodules/data"), ("circuit_kahypar", "circuit_kahypar")):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(REPO / rel)]
            sys.modules[name] = mod
    from elda.datamodules.data.circuit_source_net_tokenizer import CircuitSourceNetTokenizer
    from elda.datamodules.data.circuit_pin_slot_tokenizer import PinSlotSpec
    from circuit_kahypar.pin_spec_table import CellPinSpecTable
    from tools.export_v2_pin_slot_strict import load_mapping
    from transformers import LogitsProcessor
    meta = torch.load(DATA / "meta.pre_strict_no_cross_duplicate.pt", weights_only=False, map_location="cpu")
    mapping = load_mapping(DATA / "mapping_v61.txt")
    table = CellPinSpecTable(liberty_path=LIB, allow_fallback=True)
    table.pre_register_cells(mapping.values())
    specs, names = {}, {"__EXCESS__", "__UNKNOWN__"}
    for cell in mapping.values():
        spec = table.get_cell_pin_spec(cell)
        specs[cell] = PinSlotSpec(inputs=list(spec.inputs), outputs=list(spec.outputs), min_required_outputs=int(spec.min_required_outputs))
        names.update(spec.inputs)
        names.update(spec.outputs)
    tok = CircuitSourceNetTokenizer(max_length=24576, net_id=int(meta["net_id"]), boundary_stub_id=int(meta["boundary_stub_id"]),
                                    label_to_cell=mapping, pin_specs=specs)
    tok.set_num_nodes(int(meta["max_num_nodes"]))
    tok.set_pin_name_vocab(list(names))
    tok.set_num_node_and_edge_types(int(meta["boundary_stub_id"]) + 1, 4)
    source = REPO / "elda/models/seq_models.py"
    tree = ast.parse(source.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("GrammarDeadEndError", "ELDAGrammar")]
    assert len(nodes) == 2
    namespace = {"torch": torch, "math": math, "LogitsProcessor": LogitsProcessor, "OrderedDict": OrderedDict}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    _RUNTIME = tok, namespace["ELDAGrammar"]
    return _RUNTIME


class GRULM(nn.Module):
    def __init__(self, vocab, pad):
        super().__init__()
        self.embedding = nn.Embedding(vocab, 128, padding_idx=pad)
        self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True)
        self.bias = nn.Parameter(torch.zeros(vocab))

    def forward(self, x, hidden=None):
        values, hidden = self.gru(self.embedding(x), hidden)
        logits = nn.functional.linear(values, self.embedding.weight, self.bias)
        return logits, hidden


def freeze():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    tok, _ = runtime()
    train_path = DATA / "train_source_clean.pre_strict_no_cross_duplicate.txt"
    val_path = DATA / "val_source_clean.pre_strict_no_cross_duplicate.txt"
    train = train_path.read_text().splitlines()
    val = val_path.read_text().splitlines()
    assert len(train) == 171192 and len(val) == 9639 and not set(train) & set(val)
    rng = random.Random(20261027)
    chosen_train = rng.sample(train, 20000)
    chosen_val = rng.sample(val, 64)
    files = [train_path, val_path, DATA / "meta.pre_strict_no_cross_duplicate.pt", DATA / "mapping_v61.txt", LIB,
             Path(__file__), REPO / "elda/models/seq_models.py", REPO / "elda/datamodules/data/circuit_source_net_tokenizer.py",
             REPO / "elda/datamodules/data/circuit_source_net_schema.py", REPO / "tools/export_v2_pin_slot_strict.py",
             REPO / "tools/export_assembled_graph_netlist.py", REPO / "tools/validate_exported_netlist_structure.py",
             HERE / "run_20261025/evaluation_corrections/calibration.json"]
    model = GRULM(len(tok), tok.pad)
    p = {"purpose": "Preliminary second learned architecture; not capacity/data/training-budget matched superiority",
        "ELDA_unchanged": True, "architecture": "2-layer128 GRU, embedding128, tied input/output weights",
        "vocabulary": len(tok), "parameter_count": sum(p.numel() for p in model.parameters()),
        "tokenizer": {"max_num_nodes": tok.max_num_nodes, "pins": tok.pin_names, "cell_type_count": tok.num_node_types,
                      "sos": tok.sos, "eos": tok.eos, "pad": tok.pad},
        "data_lineage": "Frozen ELDA pre-audit train/val lists; label-blind subsets; no test objects or target profiles",
        "train_paths": chosen_train, "validation_paths": chosen_val,
        "training": {"seed": 20261027, "updates": 2000, "batch_size": 4, "chunk_length": 256,
                     "hidden_carry": "TBPTT across chunks; detach between updates; reset at new circuit",
                     "optimizer": "AdamW", "learning_rate": .001, "weight_decay": .01,
                     "gradient_clip_norm": 1., "validation_interval": 250, "selection": "lowest unmasked real-validation token NLL",
                     "masked_training": False, "ignore_PAD": True, "include_EOS": True},
        "generation": {"attempts": 128, "seed": "20260629+index", "top_k": 20, "temperature": 1.,
                       "max_length": 24576, "mask_mode": "reference", "prefix": "SOS only", "timeout_seconds": 300,
                       "no_retry": True, "no_repair": True, "no_replacement": True},
        "CSM": "Execute unchanged AST class definitions from hashed seq_models.py; avoid unrelated Lightning initialization",
        "controls": "First128 frozen ELDA and Frequency attempts, no new ELDA generation",
        "evaluation": "All-attempt completion/export/Yosys; native distribution only over completed objects with denominators; fixed training-derived kernel",
        "limitations": ["One training seed, short pilot,20k available objects with actual objects/tokens seen reported.",
                        "CSM code is current audited reference implementation; archived controls use frozen outputs, not a fresh rerun.",
                        "Unequal model capacity and training budget; validation learning curve determines interpretation.",
                        "This GRU-SD is an added baseline, not a faithful reproduction of GraphRNN or a published endpoint-complete method."],
        "source_sha256": {str(p): sha(p) for p in files}}
    path = OUT / "frozen_protocol.json"
    if path.exists():
        assert {k: v for k, v in read(path).items() if k != "created_utc"} == p
    else:
        write(path, {**p, "created_utc": now()})
    status("protocol_frozen", parameters=p["parameter_count"], vocabulary=len(tok))
    print({"parameters": p["parameter_count"], "vocabulary": len(tok)}, flush=True)


def source_check():
    p = read(OUT / "frozen_protocol.json")
    assert all(sha(path) == value for path, value in p["source_sha256"].items())
    return p


def tokenize_one(path):
    torch.set_num_threads(1)
    tok, _ = runtime()
    start = time.monotonic()
    try:
        raw = subprocess.run(["cat", "--", path], capture_output=True, timeout=10, check=True).stdout
        graph = torch.load(io.BytesIO(raw), weights_only=False, map_location="cpu")
        seq = tok.tokenize(graph).reshape(-1)
        assert 2 <= len(seq) <= 24576 and int(seq[0]) == tok.sos and int(seq[-1]) == tok.eos
        assert not tok.last_overlength
        return {"path": path, "sequence_bytes": seq.to(torch.int32).numpy().tobytes(), "token_count": len(seq),
                "seconds": time.monotonic() - start, "source_sha256": __import__("hashlib").sha256(raw).hexdigest()}
    except Exception as exc:
        return {"path": path, "error": repr(exc), "seconds": time.monotonic() - start}


def prepare(workers):
    p = source_check()
    records = {}
    if (OUT / "tokens.pt").exists():
        assert read(OUT / "tokenization_audit.json")["cache_sha256"] == sha(OUT / "tokens.pt")
        return
    paths = p["train_paths"] + p["validation_paths"]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(tokenize_one, path) for path in paths]
        for i, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records[record["path"]] = record
            if i % 1000 == 0:
                status("tokenizing", completed=i, planned=len(paths))
                print({"tokenized": i}, flush=True)
    failures = [r for r in records.values() if "error" in r]
    write(OUT / "tokenization_failures.json", failures)
    assert not failures, f"Tokenization failures retained; no replacement: {len(failures)}"
    tensor = lambda x: torch.frombuffer(bytearray(records[x]["sequence_bytes"]), dtype=torch.int32).clone()
    torch.save({"train": [tensor(x) for x in p["train_paths"]],
                "val": [tensor(x) for x in p["validation_paths"]]}, OUT / "tokens.pt")
    audit = {"successes": len(records), "failures": 0, "source_sha256": {path: r["source_sha256"] for path, r in records.items()},
             "cache_sha256": sha(OUT / "tokens.pt"), "protocol_sha256": sha(OUT / "frozen_protocol.json"),
             "train_tokens_available": sum(records[x]["token_count"] for x in p["train_paths"]),
             "validation_tokens": sum(records[x]["token_count"] for x in p["validation_paths"])}
    write(OUT / "tokenization_audit.json", audit)
    status("tokens_ready", examples=len(records))


@torch.no_grad()
def validation(model, sequences, pad):
    model.eval()
    total, correct, tokens = 0., 0, 0
    content_loss, content_correct, content_tokens = 0., 0, 0
    tok, _ = runtime()
    for start in range(0, len(sequences), 4):
        batch = sequences[start:start + 4]
        hidden = None
        for offset in range(0, max(len(s) for s in batch) - 1, 256):
            x = torch.full((len(batch), 256), pad, dtype=torch.long)
            y = torch.full_like(x, pad)
            for i, seq in enumerate(batch):
                length = min(256, len(seq) - 1 - offset)
                if length > 0:
                    x[i, :length] = seq[offset:offset + length]
                    y[i, :length] = seq[offset + 1:offset + length + 1]
            scores, hidden = model(x, hidden)
            mask = y != pad
            losses = nn.functional.cross_entropy(scores.reshape(-1, scores.shape[-1]), y.reshape(-1), ignore_index=pad, reduction="none").reshape_as(y)
            total += losses.sum().item()
            correct += int(((scores.argmax(-1) == y) & mask).sum())
            tokens += int(mask.sum())
            content = mask & (y >= tok.idx_offset)
            content_loss += losses[content].sum().item()
            content_correct += int(((scores.argmax(-1) == y) & content).sum())
            content_tokens += int(content.sum())
    return {"validation_NLL": total / tokens, "validation_accuracy": correct / tokens, "tokens": tokens,
            "content_token_NLL": content_loss / content_tokens, "content_token_accuracy": content_correct / content_tokens,
            "content_tokens": content_tokens}


def train():
    p = source_check()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(p["training"]["seed"])
    cache = torch.load(OUT / "tokens.pt", weights_only=False, map_location="cpu")
    assert sha(OUT / "tokens.pt") == read(OUT / "tokenization_audit.json")["cache_sha256"]
    trainseq, valseq = cache["train"], cache["val"]
    model = GRULM(p["vocabulary"], p["tokenizer"]["pad"])
    cfg, pad = p["training"], p["tokenizer"]["pad"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    rng = random.Random(cfg["seed"])
    order = list(range(len(trainseq)))
    rng.shuffle(order)
    available = iter(order)
    active, positions = [None] * 4, [0] * 4
    hidden, tokens_seen, seen, trace = None, 0, set(), []
    begin = time.monotonic()
    initial = validation(model, valseq, pad)
    best, best_step = initial["validation_NLL"], 0
    trace.append({"step": 0, "training_tokens_seen": 0, "distinct_training_objects_seen": 0, **initial})
    # Retain an initial checkpoint too; selection may never be silently undefined.
    torch.save({"model": model.state_dict(), "step": 0, "validation": initial, "protocol_sha256": sha(OUT / "frozen_protocol.json")}, OUT / "best.pt")
    for step in range(1, cfg["updates"] + 1):
        reset = torch.zeros(4, dtype=torch.bool)
        for i in range(4):
            if active[i] is None or positions[i] >= len(trainseq[active[i]]) - 1:
                try:
                    index = next(available)
                except StopIteration:
                    rng.shuffle(order)
                    available = iter(order)
                    index = next(available)
                active[i], positions[i], reset[i] = index, 0, True
                seen.add(index)
        if hidden is not None:
            hidden = hidden.detach() * (~reset)[None, :, None]
        x = torch.full((4, 256), pad, dtype=torch.long)
        y = torch.full_like(x, pad)
        for i, index in enumerate(active):
            seq, offset = trainseq[index], positions[i]
            length = min(256, len(seq) - 1 - offset)
            x[i, :length], y[i, :length] = seq[offset:offset + length], seq[offset + 1:offset + length + 1]
            positions[i] += length
        model.train()
        scores, hidden = model(x, hidden)
        loss = nn.functional.cross_entropy(scores.reshape(-1, scores.shape[-1]), y.reshape(-1), ignore_index=pad)
        assert bool(torch.isfinite(loss))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"])
        optimizer.step()
        tokens_seen += int((y != pad).sum())
        if step % cfg["validation_interval"] == 0:
            result = validation(model, valseq, pad)
            entry = {"step": step, "training_loss": float(loss), "training_tokens_seen": tokens_seen,
                     "distinct_training_objects_seen": len(seen), "seconds": time.monotonic() - begin, **result}
            trace.append(entry)
            write(OUT / "training_trace.json", trace)
            if result["validation_NLL"] < best:
                best, best_step = result["validation_NLL"], step
                torch.save({"model": model.state_dict(), "step": step, "validation": result,
                            "protocol_sha256": sha(OUT / "frozen_protocol.json")}, OUT / "best.pt")
            status("training", step=step, planned=cfg["updates"], best_step=best_step, **result)
            print(entry, flush=True)
    write(OUT / "training_complete.json", {"created_utc": now(), "best_step": best_step, "best_validation_NLL": best,
          "initial_validation": initial, "training_tokens_seen": tokens_seen, "distinct_training_objects_seen": len(seen),
          "training_seconds": time.monotonic() - begin, "checkpoint_sha256": sha(OUT / "best.pt"), "parameter_count": sum(p.numel() for p in model.parameters())})
    status("training_complete", best_step=best_step)


def alarm_handler(signum, frame):
    raise TimeoutError("Fixed300-second single-attempt budget exceeded")


def sample_one(index):
    torch.set_num_threads(1)
    tok, Grammar = runtime()
    p = read(OUT / "frozen_protocol.json")
    directory = OUT / "attempts" / f"attempt_{index:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "report.json"
    if path.exists():
        return read(path)
    obj = torch.load(OUT / "best.pt", weights_only=False, map_location="cpu")
    model = GRULM(len(tok), tok.pad)
    model.load_state_dict(obj["model"])
    model.eval()
    torch.manual_seed(20260629 + index)
    grammar = Grammar(tok, batch_size=1, device="cpu", mask_mode="reference")
    ids, hidden = [tok.sos], None
    row = {"attempt": index, "seed": 20260629 + index, "token_decode_valid": False, "native_complete": False,
           "strict_pass": False, "yosys_valid": False, "failure_stage": "", "no_retry": True, "no_repair": True,
           "checkpoint_sha256": sha(OUT / "best.pt"), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    start = time.monotonic()
    signal.signal(signal.SIGALRM, alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, p["generation"]["timeout_seconds"])
    try:
        with torch.no_grad():
            for step in range(p["generation"]["max_length"] - 1):
                scores, hidden = model(torch.tensor([[ids[-1]]]), hidden)
                masked = grammar(torch.tensor([ids]), scores[:, -1, :].clone())
                legal = torch.isfinite(masked[0])
                if not bool(legal.any()):
                    raise RuntimeError("CSM has no legal continuation")
                k = min(20, int(legal.sum()))
                values, choices = torch.topk(masked[0], k)
                selected = int(torch.multinomial(torch.softmax(values, -1), 1))
                token = int(choices[selected])
                ids.append(token)
                if token == tok.eos:
                    break
        signal.setitimer(signal.ITIMER_REAL, 0)
        sequence = torch.tensor(ids)
        torch.save(sequence, directory / "tokens.pt")
        audit = tok.audit_tokens(sequence)
        row.update(audit)
        from audit_frozen import complete, payload_feature
        row["native_complete"] = complete(row)
        if not row["native_complete"]:
            row["failure_stage"] = "incomplete_or_invalid_object"
        else:
            from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict
            from tools.export_assembled_graph_netlist import parse_liberty_pin_specs, run_yosys_flow
            from tools.validate_exported_netlist_structure import validate_verilog
            payload, _ = tok.parse_tokens(sequence)
            write(directory / "payload.json", payload)
            write(directory / "feature.json", payload_feature(payload))
            graph = tok.decode(sequence)
            torch.save(graph, directory / "decoded_graph.pt")
            liberty = parse_liberty_pin_specs(LIB)
            records, drivers, loads, summary, multi = build_strict_records(graph, net_id=tok.net_id,
                boundary_stub_id=tok.boundary_stub_id, label_to_cell=tok.label_to_cell, liberty=liberty, multidriver_policy="error")
            netlist, name = directory / "candidate.verify_only.v", f"gru_pilot_{index:04d}"
            emit_strict(records, drivers, loads, output_path=netlist, module_name=name, liberty=liberty, multidriver_policy="error")
            structural = validate_verilog(netlist, module_name=name, liberty_path=LIB, generated_gate_count=len(records))
            row.update(strict_summary=summary, structural=structural)
            row["strict_pass"] = bool(not multi and summary.get("strict_missing_required_input_pins", 0) == 0
                and summary.get("strict_missing_min_output_count", 0) == 0 and summary.get("deterministic_split_count", 0) == 0
                and not structural.get("hard_failure", False) and structural.get("same_net_reused_within_cell_count", 0) == 0)
            if row["strict_pass"]:
                yosys = run_yosys_flow(verilog_path=netlist, module_name=name, output_dir=directory, liberty_path=LIB,
                                      yosys_bin="/opt/OpenROAD/oss-cad-suite/bin/yosys")
                row["yosys"] = yosys
                row["yosys_valid"] = bool(yosys.get("yosys_read_verilog_pass") and yosys.get("yosys_check_pass") and yosys.get("yosys_synth_pass"))
            if not row["strict_pass"]:
                row["failure_stage"] = "strict_export"
            elif not row["yosys_valid"]:
                row["failure_stage"] = "yosys"
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        row.update(failure_stage="timeout" if isinstance(exc, TimeoutError) else "generation_or_export_error", error=repr(exc))
        torch.save(torch.tensor(ids), directory / "tokens.pt")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    row.update(sequence_length=len(ids), EOS_terminated=ids[-1] == tok.eos, seconds=time.monotonic() - start)
    write(path, row)
    return row


def sample(workers):
    source_check()
    assert sha(OUT / "best.pt") == read(OUT / "training_complete.json")["checkpoint_sha256"]
    reports = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(sample_one, i) for i in range(128)]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            reports.append(row)
            status("generating", completed=i, planned=128)
            print({"complete": i, "attempt": row["attempt"], "length": row["sequence_length"], "native": row["native_complete"],
                   "yosys": row["yosys_valid"], "seconds": row["seconds"], "failure": row["failure_stage"]}, flush=True)
    write(OUT / "all_attempts.json", sorted(reports, key=lambda r: r["attempt"]))
    status("generation_complete", attempts=128)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "prepare", "train", "sample"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action in ("prepare", "sample"):
        {"prepare": prepare, "sample": sample}[args.action](args.workers)
    else:
        {"freeze": freeze, "train": train}[args.action]()
