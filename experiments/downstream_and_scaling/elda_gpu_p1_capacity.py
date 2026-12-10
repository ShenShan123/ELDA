"""Authorized single-GPU ELDA-small and asynchronous generation profiling.

Fixed before training: one model/seed, full sequences, validation selection,
all attempts retained. Never changes original weights or baseline archives.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import random
import resource
import signal
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from transformers import LogitsProcessorList

import elda_p1_capacity as core
import elda_p1_capacity_evaluate as evaluation
from audit_frozen import HERE, HF, REPO, complete, read, sha, write, write_csv

ROOT = HERE / "run_20261027_p1_capacity_gpu"
SMALL = ROOT / "small"
PROFILE = ROOT / "profile"
OUT = ROOT / "evaluation"
UPDATES = 6000
SEED = 20261027


def bind():
    # Reuse immutable exporters/metric code with a separate output namespace.
    core.ROOT, core.SMALL, core.PROFILE = ROOT, SMALL, PROFILE
    evaluation.OUT = OUT


def gpu_snapshot():
    return subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()


def setup_gpu():
    p = read(ROOT / "frozen_protocol.json")
    assert torch.cuda.is_available(), "Run on the authorized GPU host, outside the device-hidden sandbox"
    os.sched_setaffinity(0, set(p["hardware"]["CPU_affinity"]))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.30, 0)
    assert str(torch.cuda.get_device_properties(0).uuid) == p["hardware"]["GPU_uuid"]
    begin=time.monotonic()
    while True:
        free, total = torch.cuda.mem_get_info()
        if free >= 14 * 2**30: break
        core.status(ROOT,"waiting_for_GPU_memory",free_GiB=free/2**30,required_GiB=14)
        if time.monotonic()-begin >= 2*3600:
            raise RuntimeError("GPU admission budget exhausted; no other job stopped or request attempted")
        time.sleep(30)
    return p


def freeze():
    assert torch.cuda.is_available()
    assert not (ROOT / "frozen_protocol.json").exists()
    base = read(HERE / "run_20261027_p1_capacity/frozen_protocol.json")
    order = base["data"]["training_order"]
    old_val = base["data"]["validation_paths"]
    vals = (core.pilot.DATA / "val_source_clean.pre_strict_no_cross_duplicate.txt").read_text().splitlines()
    remaining = sorted(set(vals) - set(old_val))
    extra = random.Random(SEED).sample(remaining, 192)
    assert not set(order) & set(old_val + extra)
    props = torch.cuda.get_device_properties(0)
    sources = dict(base["sources_sha256"])
    for f in (Path(__file__), HERE / "run_20261027_p1_small_preflight/gpu_training_benchmark.json",
              HERE / "run_20261027_p1_small_preflight/gpu_long_sequence_check.json",
              HERE / "run_20261027_p1_small_preflight/gpu_generation_checks.json",
              HERE / "run_20261027_p1_capacity/frozen_protocol.json",
              HERE / "run_20261027_p1_capacity/small/tokens.pt",
              HERE / "run_20261027_p1_capacity/small/tokenization_audit.json"):
        sources[str(f)] = sha(f)
    p = {"created_utc": core.stamp(), "study": "GPU branch after access explicitly authorized; one fixed ELDA-small configuration and P1",
        "CPU_branch_preserved": "CPU small stopped after early updates; no generated quality results or validation improvements used for this design",
        "main_checkpoint_and_original_results_unchanged": True,
        "sources_sha256": sources,
        "hardware": {"GPU_uuid": str(props.uuid), "GPU_name": props.name, "GPU_total_bytes": props.total_memory,
            "physical_GPU_index": os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "device": "cuda:0",
            "CPU_affinity": sorted(os.sched_getaffinity(0))[8:12], "threads": 4,
            "allocator_cap_fraction": .3, "minimum_free_GiB": 14, "admission_wait_max_hours":2,"shared_GPU": True,
            "torch": torch.__version__, "CUDA": torch.version.cuda, "initial_nvidia_smi": gpu_snapshot()},
        "model": base["model"],
        "data": {"training_order": order, "training_population": 171192, "prepared_training_objects": 48000,
            "validation_paths": old_val + extra, "validation_objects": 256,
            "lineage": "Full frozen historical ELDA train/val populations; common11390 test reference removes historical training exact overlaps",
            "no_truncation": True, "context": 24576, "no_TBPTT": True},
        "training": {"seed": SEED, "max_updates": UPDATES, "microbatch": 1, "gradient_accumulation": 8,
            "max_full_circuits": 48000, "wall_budget_hours": 36,
            "optimizer": "AdamW", "learning_rate": 6e-5, "betas": [.9, .95], "weight_decay": .1, "gradient_clip": 1.,
            "precision": "fp32 parameters/optimizer, bf16 autocast forward, fp32 cross entropy; no GradScaler needed for bf16",
            "schedule": "Relative paper rule:60update warmup,5400schedule steps,minimum factor0.1",
            "loss": "Mean next-token CE per full circuit, averaged over8 circuits; all targets including EOS; no grammar mask; 256-position loss-head rematerialization only",
            "validation_every_updates": 250, "save_every_updates": 25,
            "adaptive_gradient_checkpointing": "As original recipe, enable whole-transformer rematerialization for sequences>=16384 tokens; same full attention/targets",
            "selection": "Minimum token-weighted NLL on all tokens of fixed256 real validation objects, including initial checkpoint; no generation-based selection",
            "termination": "6000updates or first completed update after36h total training+validation; retain terminal and selected exposures separately"},
        "generation": {**base["generation"], "timeout_seconds": 1800,
            "precision": "fp32 parameters with bf16 autocast; full archive remains unchanged"},
        "profiling": {**base["profiling"], "device": "One fixed A100, shared with existing jobs; batch1, bf16 frozen full checkpoint, topk20,temp1,max24576",
            "process": "One dedicated fresh profiling process; resident full model reused across requests; each request discards KV/CSM and empties unused CUDA allocator blocks after256token warmup. Lifetime RSS peak spans profile process, generation RSS peak is per request.",
            "timing": "Boundary synchronization only. GPU CUDA events around each model forward; CPU perf_counter around forward launch and CSM. CPU host phases add to total, but CUDA event times are a different nonadditive clock.",
            "CSM_interpretation": "Whole host CSM call may wait for prior GPU work. _advance/_allowed are Python algorithm sub-times, not that wait. Do not call inclusive host CSM time pure algorithm overhead.",
            "isolated_overhead": "Every fresh generated trace is replayed with and without CSM, same inputs/KV/model/temperature/topk/softmax/multinomial and stored next token. Order alternates by request index, no per-token synchronization. Difference in replay total is conditional incremental CSM cost, not free-generation counterfactual.",
            "replay_legality": "With-CSM replay checks actual trace token finite under current mask; check counters/coverage; no-CSM trace does not claim legal native output",
            "memory": "Reset GPU peaks after warmup; allocated/reserved peaks include resident weights+KV+CSM, not CSM-only. CPU RSS sample10ms and lifetime ru_maxrss also reported.",
            "instrumentation_check": "First request per archived stratum repeated once without timing wrappers, identical RNG; preserve exact-token comparison and wall ratio",
            "execution": "Training and profiling run sequentially on same GPU; do not stop or alter other jobs; report shared-GPU snapshots"},
        "evaluation": base["evaluation"],
        "limitations": ["One small-model training seed; full checkpoint has much greater/preceding training exposure.",
            "Small bf16 autocast with fp32 optimizer differs from original bf16-true training; matching parameter count is not a fully controlled capacity causal effect.",
            "GPU is shared with unrelated tasks; observed latency is not exclusive-device throughput.",
            "Fixed-trace replay isolates CSM on that trace, not changes in output length or distribution caused by unconstrained generation.",
            "Common cell projection removes direction/endpoint semantics; no native completeness or functional-equivalence claim for G2PT."]}
    write(ROOT / "frozen_protocol.json", p)
    write(SMALL / "config.json", core.config().to_dict())
    core.status(ROOT, "GPU_protocol_frozen", parameters=13427680, GPU=props.name)


def prepare():
    import multiprocessing
    p = core.check()
    if (SMALL / "tokens.pt").exists():
        assert sha(SMALL / "tokens.pt") == read(SMALL / "tokenization_audit.json")["cache_sha256"]
        return
    old = torch.load(HERE / "run_20261027_p1_capacity/small/tokens.pt", map_location="cpu", weights_only=False)
    old_audit = read(HERE / "run_20261027_p1_capacity/small/tokenization_audit.json")
    train_paths = p["data"]["training_order"][:48000]
    additional = train_paths[16000:] + p["data"]["validation_paths"][64:]
    records = {}
    with ProcessPoolExecutor(max_workers=12, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(core.pilot.tokenize_one, path) for path in additional]
        for n, f in enumerate(as_completed(futures), 1):
            row = f.result(); records[row["path"]] = row
            if n % 1000 == 0:
                core.status(SMALL, "tokenizing", additional_done=n, additional_planned=len(additional))
                print({"additional_tokenized": n}, flush=True)
    failures = [r for r in records.values() if "error" in r]
    write(SMALL / "tokenization_failures.json", failures)
    assert not failures, "No silent replacement of tokenization failures"
    tensor = lambda path: torch.frombuffer(bytearray(records[path]["sequence_bytes"]), dtype=torch.int32).clone()
    train = old["train"] + [tensor(path) for path in train_paths[16000:]]
    val = old["val"] + [tensor(path) for path in p["data"]["validation_paths"][64:]]
    torch.save({"train": train, "val": val}, SMALL / "tokens.pt")
    write(SMALL / "tokenization_audit.json", {"cache_sha256": sha(SMALL / "tokens.pt"),
        "train_objects": len(train), "validation_objects": len(val), "train_target_tokens": sum(len(s)-1 for s in train),
        "validation_target_tokens": sum(len(s)-1 for s in val), "failures": 0,
        "training_sources_sha256": {**old_audit["training_sources_sha256"], **{path: r["source_sha256"] for path,r in records.items()}}})
    core.status(SMALL, "tokens_ready", train_objects=len(train), validation_objects=len(val))


def factor(step):
    if step < 60: return step / 60
    return .1 + .9 * .5 * (1 + math.cos(math.pi * min(1., (step - 60) / 5340)))


@torch.inference_mode()
def validate(model, seqs):
    model.eval(); total, count = 0., 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for s in seqs:
            n = len(s)-1
            total += float(core.loss_for_sequence(model, s.cuda())) * n; count += n
    return {"validation_NLL": total/count, "validation_target_tokens": count, "validation_objects": len(seqs)}


def train():
    p = core.check(); setup_gpu(); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    data = torch.load(SMALL / "tokens.pt", map_location="cpu", weights_only=False)
    assert sha(SMALL / "tokens.pt") == read(SMALL / "tokenization_audit.json")["cache_sha256"]
    model = core.LlamaForCausalLM(core.config()).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, betas=(.9,.95), weight_decay=.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    trace, tokens, start_step, previous = [], 0, 0, 0.
    if (SMALL / "last.pt").exists():
        s = torch.load(SMALL / "last.pt", map_location="cpu", weights_only=False)
        assert s["protocol_sha256"] == sha(ROOT / "frozen_protocol.json")
        model.load_state_dict(s["model"]);opt.load_state_dict(s["optimizer"]);sched.load_state_dict(s["scheduler"])
        torch.set_rng_state(s["torch_rng"]);torch.cuda.set_rng_state_all(s["cuda_rng"])
        trace,tokens,start_step,previous = s["trace"],s["targets_seen"],s["step"],s["seconds"]
    begin = time.perf_counter()
    best = min((r["validation_NLL"] for r in trace),default=float("inf"))
    best_step = min(trace,key=lambda r:r["validation_NLL"])["step"] if trace else 0
    elapsed = lambda: previous + time.perf_counter()-begin
    def assess(step, loss=None):
        nonlocal best,best_step
        r={"step":step,"targets_seen":tokens,"circuits_seen":step*8,"training_loss":loss,
            "learning_rate":opt.param_groups[0]["lr"],**validate(model,data["val"])}
        torch.cuda.synchronize();r["seconds"]=elapsed();trace.append(r)
        core.atomic_json(SMALL/"training_trace.json",trace)
        if r["validation_NLL"] < best:
            best,best_step=r["validation_NLL"],step
            core.save_torch(SMALL/"best.pt",{"model":model.state_dict(),"step":step,"targets_seen":tokens,
                "circuits_seen":step*8,"validation":r,"protocol_sha256":sha(ROOT/"frozen_protocol.json")})
        print(r,flush=True)
    def save(step):
        core.save_torch(SMALL/"last.pt",{"model":model.state_dict(),"optimizer":opt.state_dict(),
            "scheduler":sched.state_dict(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
            "step":step,"targets_seen":tokens,"circuits_seen":step*8,"seconds":elapsed(),"trace":trace,
            "protocol_sha256":sha(ROOT/"frozen_protocol.json")})
    if not trace: assess(0);save(0)
    step=start_step; stop="maximum_updates"
    for step in range(start_step+1,UPDATES+1):
        model.train();opt.zero_grad(set_to_none=True); losses=[]
        for j in range(8):
            s=data["train"][(step-1)*8+j].cuda()
            if len(s)>=16384:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            else:model.gradient_checkpointing_disable()
            with torch.autocast("cuda",dtype=torch.bfloat16):loss=core.loss_for_sequence(model,s,True)
            assert bool(torch.isfinite(loss));(loss/8).backward();tokens+=len(s)-1;losses.append(float(loss.detach()))
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));opt.step();sched.step()
        if step%250==0:assess(step,float(np.mean(losses)))
        if step%25==0:save(step)
        if step%5==0:
            core.status(SMALL,"training",step=step,max_updates=UPDATES,targets_seen=tokens,circuits_seen=step*8,
                best_step=best_step,best_validation_NLL=best,elapsed_seconds=elapsed(),
                estimated_remaining_hours=elapsed()/step*(UPDATES-step)/3600,
                GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(),gradient_norm=norm)
        if elapsed()>=36*3600:
            stop="fixed_wall_budget"
            if trace[-1]["step"]!=step:assess(step,float(np.mean(losses)))
            break
    save(step)
    selected=torch.load(SMALL/"best.pt",map_location="cpu",weights_only=False)
    write(SMALL/"training_complete.json",{"created_utc":core.stamp(),"stop_reason":stop,"terminal_step":step,
        "terminal_targets_seen":tokens,"terminal_circuits_seen":step*8,"selected_step":best_step,
        "selected_targets_seen":selected["targets_seen"],"selected_circuits_seen":selected["circuits_seen"],
        "selected_validation_NLL":best,"seconds":elapsed(),"checkpoint_sha256":sha(SMALL/"best.pt"),
        "parameter_count":13427680,"protocol_sha256":sha(ROOT/"frozen_protocol.json")})
    core.status(SMALL,"training_complete",selected_step=best_step,terminal_step=step)


class CudaMeters:
    def __init__(self,model,Grammar,tok,enabled=True):
        self.cpu=Counter();self.events=[];self.handles=[];self.current=None
        meters=self
        class Timed(Grammar):
            def _advance(self,*a,**kw):
                t=time.perf_counter()
                try:return super()._advance(*a,**kw)
                finally:meters.cpu["CSM_state_update_CPU_seconds"]+=time.perf_counter()-t
            def _allowed(self,*a,**kw):
                t=time.perf_counter()
                try:return super()._allowed(*a,**kw)
                finally:meters.cpu["CSM_allowed_CPU_seconds"]+=time.perf_counter()-t
            def __call__(self,*a,**kw):
                t=time.perf_counter()
                try:return super().__call__(*a,**kw)
                finally:meters.cpu["CSM_host_inclusive_seconds"]+=time.perf_counter()-t
        t=time.perf_counter();self.grammar=(Timed if enabled else Grammar)(tok,1,"cuda",mask_mode="reference")
        self.cpu["CSM_init_CPU_seconds"]=time.perf_counter()-t
        if enabled:
            def before(*a):
                self.current=(time.perf_counter(),torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                self.current[1].record()
            def after(*a):
                self.current[2].record();self.events.append(self.current[1:])
                self.cpu["model_forward_host_seconds"]+=time.perf_counter()-self.current[0]
            self.handles=[model.register_forward_pre_hook(before),model.register_forward_hook(after)]
    def finish(self):
        torch.cuda.synchronize()
        for h in self.handles:h.remove()
        return {**self.cpu,"model_forward_GPU_event_seconds":sum(a.elapsed_time(b) for a,b in self.events)/1000,
            "model_forward_calls":len(self.events)}


def warmup(model,tok):
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        model.generate(torch.tensor([[tok.sos]],device="cuda"),max_new_tokens=256,min_new_tokens=256,
            do_sample=False,pad_token_id=tok.pad,eos_token_id=tok.eos)
    torch.cuda.synchronize();torch.cuda.empty_cache()


def generate(model,index,directory,profiling=False,instrument=True):
    tok,Grammar=core.pilot.runtime();p=read(ROOT/"frozen_protocol.json")
    request=p["profiling"]["requests"][index] if profiling else {}
    seed=request.get("seed",20260629+index)
    warmup(model,tok)
    meters=CudaMeters(model,Grammar,tok,enabled=instrument)
    seq=torch.tensor([tok.sos]);last=[torch.tensor([[tok.sos]],device="cuda")]
    class SavePrefix:
        def __call__(self,input_ids,scores):last[0]=input_ids;return scores
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    baseline=torch.cuda.memory_allocated();reserved=torch.cuda.memory_reserved()
    row={"attempt":index,"seed":seed,**request,"device":"cuda:0","token_decode_valid":False,
        "native_complete":False,"strict_pass":False,"yosys_valid":False,"failure_stage":"",
        "protocol_sha256":sha(ROOT/"frozen_protocol.json"),"no_retry":True,"no_repair":True,
        "GPU_baseline_allocated_bytes":baseline,"GPU_baseline_reserved_bytes":reserved,
        "instrumented":instrument,"shared_GPU_snapshot_before":gpu_snapshot()}
    row["checkpoint_sha256"]=p["sources_sha256"][str(core.WEIGHTS)] if profiling else read(SMALL/"training_complete.json")["checkpoint_sha256"]
    start=time.perf_counter();signal.signal(signal.SIGALRM,core.timeout_handler);signal.setitimer(signal.ITIMER_REAL,3600 if profiling else 1800)
    try:
        with core.RSSMonitor() as mem,torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            seq=model.generate(torch.tensor([[tok.sos]],device="cuda"),do_sample=True,top_k=20,top_p=1.,temperature=1.,
                max_length=24576,use_cache=True,logits_processor=LogitsProcessorList([SavePrefix(),meters.grammar,core.safety(tok)]),
                pad_token_id=tok.pad,eos_token_id=tok.eos)[0]
            torch.cuda.synchronize()
    except Exception as exc:
        seq=last[0][0]
        row.update(error=repr(exc),failure_stage="timeout" if isinstance(exc,TimeoutError) else "generation")
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);torch.cuda.synchronize();row["generation_seconds"]=time.perf_counter()-start
    row.update(meters.finish());seq=seq.detach().cpu();directory.mkdir(parents=True,exist_ok=True)
    row.update(sequence_length=len(seq),generated_tokens=len(seq)-1,EOS_terminated=bool(seq[-1]==tok.eos),
        GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(),GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        CPU_generation_baseline_RSS_bytes=mem.baseline,CPU_generation_sampled_peak_RSS_bytes=mem.peak,
        CPU_process_lifetime_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        shared_GPU_snapshot_after=gpu_snapshot())
    if instrument:row["other_host_wall_seconds"]=row["generation_seconds"]-row.get("model_forward_host_seconds",0)-row.get("CSM_host_inclusive_seconds",0)
    torch.save(seq,directory/"tokens.pt");t=time.perf_counter()
    try:core.export_audit(seq,directory,row)
    except Exception as exc:row.update(export_error=repr(exc),failure_stage="export_audit")
    row["export_audit_seconds"]=time.perf_counter()-t;write(directory/"report.json",row)
    print({k:row.get(k) for k in ("attempt","generation_seconds","cell_count","sequence_length","yosys_valid","failure_stage")},flush=True)
    return seq,row


def replay(model,seq,with_CSM):
    """Same forced tokens/forward/sampling workload; CSM is the only switch."""
    tok,Grammar=core.pilot.runtime();ids=seq.to('cuda').reshape(1,-1)
    grammar=Grammar(tok,1,"cuda",mask_mode="reference") if with_CSM else None
    safe=core.safety(tok);cache=None;torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    legal_values=[]
    torch.cuda.synchronize();t=time.perf_counter();legal=0
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for i in range(ids.shape[1]-1):
            out=model(input_ids=ids[:,i:i+1],past_key_values=cache,use_cache=True)
            cache=out.past_key_values;scores=out.logits[:,-1,:].float()
            if grammar is not None:
                scores=grammar(ids[:,:i+1],scores)
            # Identical asynchronous trace-gather workload in BOTH replay modes.
            legal_values.append(torch.isfinite(scores.gather(1,ids[:,i+1:i+2])).reshape(()))
            scores=safe(ids[:,:i+1],scores)
            threshold=torch.topk(scores,20).values[:,-1:]
            scores=scores.masked_fill(scores<threshold,-float('inf'))
            torch.multinomial(torch.softmax(scores,dim=-1),1)
        torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    if grammar is not None:legal=int(torch.stack(legal_values).sum().item())
    return {"with_CSM":with_CSM,"seconds":elapsed,"forward_tokens":len(seq)-1,
        "legal_trace_tokens":legal if with_CSM else None,"trace_is_complete":bool(seq[-1]==tok.eos)}


def sample():
    core.check();setup_gpu();selected=read(SMALL/"training_complete.json")
    marker=SMALL/"model_selected_before_generation.json"
    if not marker.exists():write(marker,{"created_utc":core.stamp(),**selected,"projection_calibration_sha256":sha(OUT/"common_projection_calibration.json")})
    assert selected['checkpoint_sha256']==sha(SMALL/'best.pt')
    model=core.LlamaForCausalLM(core.config()).cuda()
    model.load_state_dict(torch.load(SMALL/"best.pt",map_location="cpu",weights_only=False)["model"]);model.eval()
    for i in range(256):
        d=SMALL/f"attempts/attempt_{i:04d}"
        if (d/"report.json").exists():continue
        generate(model,i,d,profiling=False,instrument=False)
        core.status(SMALL,"sampling",completed=i+1,planned=256)
    write(SMALL/"all_attempts.json",[read(SMALL/f"attempts/attempt_{i:04d}/report.json") for i in range(256)])


def profile():
    core.check();setup_gpu();model=core.load_full().to(device='cuda',dtype=torch.bfloat16)
    for i in range(30):
        d=PROFILE/f"requests/request_{i:03d}"
        if (d/"report.json").exists():seq=torch.load(d/"tokens.pt",weights_only=True)
        else:seq,_=generate(model,i,d,profiling=True,instrument=True)
        replay_path=d/"paired_trace_replay.json"
        if not replay_path.exists():
            order=[False,True] if i%2==0 else [True,False]
            results=[replay(model,seq,flag) for flag in order]
            by={r["with_CSM"]:r for r in results}
            write(replay_path,{"order":order,"runs":results,"CSM_incremental_seconds":by[True]["seconds"]-by[False]["seconds"],
                "CSM_relative_overhead":by[True]["seconds"]/by[False]["seconds"]-1,
                "all_trace_tokens_legal":by[True]["legal_trace_tokens"]==len(seq)-1})
        if i in (0,10,20):
            plain=PROFILE/f"uninstrumented/request_{i:03d}"
            if not (plain/"report.json").exists():generate(model,i,plain,profiling=True,instrument=False)
        core.status(PROFILE,"profiling",completed=i+1,planned=30)
    summarize_profile()


def summarize_profile():
    rs=[read(PROFILE/f"requests/request_{i:03d}/report.json") for i in range(30)]
    traces=[read(PROFILE/f"requests/request_{i:03d}/paired_trace_replay.json") for i in range(30)]
    for r,t in zip(rs,traces):r.update(CSM_paired_trace_incremental_seconds=t['CSM_incremental_seconds'],CSM_paired_trace_relative_overhead=t['CSM_relative_overhead'])
    keys=['generation_seconds','model_forward_GPU_event_seconds','model_forward_host_seconds','CSM_host_inclusive_seconds',
        'CSM_state_update_CPU_seconds','CSM_allowed_CPU_seconds','CSM_paired_trace_incremental_seconds',
        'CSM_paired_trace_relative_overhead','GPU_peak_allocated_bytes','GPU_peak_reserved_bytes',
        'CPU_generation_sampled_peak_RSS_bytes','sequence_length','cell_count','demand_count','source_count']
    summaries=[]
    groups=[('archived_stratum',name,[r for r in rs if r['archived_size_stratum']==name]) for name in ('small','medium','large')]
    for name,lo,hi in [('3-63',3,63),('64-79',64,79),('80-95',80,95),('96-111',96,111),('112-151',112,151)]:
        group=[r for r in rs if r.get('cell_count') is not None and lo<=r['cell_count']<=hi]
        if group:groups.append(('actual_cell_count',name,group))
    for grouping,name,group in groups:
        row={'grouping':grouping,'stratum':name,'attempts':len(group),'native_complete':sum(complete(r) for r in group),
            'strict_yosys':sum(r['strict_pass'] and r['yosys_valid'] for r in group)}
        for k in keys:
            vals=[r[k] for r in group if r.get(k) is not None]
            for suffix,q in [('q25',.25),('median',.5),('q75',.75),('min',0),('max',1)]:row[k+'_'+suffix]=float(np.quantile(vals,q)) if vals else None
        summaries.append(row)
    checks=[]
    for i in (0,10,20):
        a=torch.load(PROFILE/f'requests/request_{i:03d}/tokens.pt',weights_only=True);b=torch.load(PROFILE/f'uninstrumented/request_{i:03d}/tokens.pt',weights_only=True)
        checks.append({'request':i,'exact_token_match':torch.equal(a,b),'instrumented_over_plain_wall_ratio':rs[i]['generation_seconds']/read(PROFILE/f'uninstrumented/request_{i:03d}/report.json')['generation_seconds']})
    write(PROFILE/'all_requests.json',rs);write_csv(PROFILE/'summary.csv',summaries);write(PROFILE/'instrumentation_checks.json',checks)
    legality_consistent=all(t['all_trace_tokens_legal'] or not complete(r) for r,t in zip(rs,traces))
    write(PROFILE/'audit.json',{'passed':legality_consistent,'requests':30,
        'all30_one_shot_requests_retained':True,'paired_trace_legality_consistent_with_native_audit':legality_consistent,
        'all_paired_trace_tokens_legal':all(t['all_trace_tokens_legal'] for t in traces),
        'no_per_token_cuda_synchronize':True,'CUDA_events_and_host_clock_not_added':True,'instrumentation_checks':checks})
    core.status(PROFILE,'complete',requests=30)


def pipeline():
    core.check()
    # CPU data preparation does not need GPU; formal jobs are separate processes
    # so training allocations/context do not inflate generation memory peaks.
    for action in ('prepare','calibrate','profile','train','sample','evaluate','audit'):
        print({'starting_action':action,'utc':core.stamp()},flush=True)
        subprocess.run([sys.executable,str(Path(__file__)),action],check=True)
    core.status(ROOT,'complete',GPU_profile_requests=30,small_attempts=256)


if __name__=='__main__':
    bind();p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','prepare','train','calibrate','profile','sample','evaluate','audit','pipeline'))
    a=p.parse_args().action
    if a in ('evaluate','audit'):
        import elda_gpu_capacity_projectability as typed_evaluation
        getattr(typed_evaluation,a)()
    elif a=='calibrate':evaluation.calibrate()
    elif a=='train':
        archived_audit=PROFILE/'archived_size_replay/audit.json'
        if not archived_audit.exists():
            subprocess.run([sys.executable,str(HERE/'elda_archived_size_profile.py')],check=True)
        assert read(archived_audit)['passed']
        train()
    else:globals()[a]()
