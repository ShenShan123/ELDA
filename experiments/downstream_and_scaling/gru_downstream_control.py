"""Frozen GRU/ELDA/Frequency, equal component pools, two downstream tasks.

No generator execution. Freeze before constructing/labeling new augmentations;
finish every fit and validation-only selection before scoring either test task.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from audit_frozen import HERE, read, sha, write, write_csv
from build_downstream import budget_recipe, load_jsonl, load_specs, stitch_graph
from stitch_sta_pilot import LIBERTY, label_sta, library_cells, read_module
from activity_labels import OUT as ACT, now, simulate

OUT = HERE / "run_20261028_gru_downstream"
OLD = HERE / "run_20261025"
GRU = HERE / "run_20261027_gru_extended"
METHODS = ("ELDA", "GRU_SD", "Frequency")
POOL_SEEDS = (20261027, 20261028, 20261029)
SEEDS = (0, 1, 2)
TASKS = ("timing", "activity")
COUNTS = (4, 8, 12)
TIES = {8: 0, 4: 1, 12: 2}


def status(stage, **kw):
    write(OUT / "STATUS.json", {"stage": stage, "updated_utc": now(), **kw})


def dump_lines(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT / "frozen_protocol.json").exists():
        return check()
    known, sequential = library_cells(LIBERTY)
    old = load_jsonl(OLD / "dataset/dataset.jsonl")
    # The same label-blind size-feasible parent used by the previous cap39 study.
    parent = {}
    for row in old:
        if row["source"] == "elda_stitch":
            for c in read(row["recipe"])["components"]:
                parent[c["path"]] = c
    epool = [parent[p] for p in sorted(parent)]
    fmanifest = HERE / "pilot_fullpool_v3/FrequencySampler/pool_manifest.jsonl"
    fpool = [r for r in load_jsonl(fmanifest) if r["eligible"]]
    assert len(epool) == 103 and len(fpool) == 39
    pools, exclusions = [], []
    sources = [Path(__file__), HERE / "build_downstream.py", HERE / "stitch_sta_pilot.py",
               HERE / "train_downstream.py", HERE / "activity_labels.py", LIBERTY,
               Path("/usr/bin/sta"), Path("/opt/OpenROAD/oss-cad-suite/bin/iverilog"),
               Path("/opt/OpenROAD/oss-cad-suite/bin/vvp"), ACT / "nangate45_behavioral.v",
               OLD / "dataset/dataset.jsonl", OLD / "dataset/frozen_protocol.json",
               ACT / "dataset.jsonl", ACT / "validation_selection.json", fmanifest,
               GRU / "all_models_selected.json", GRU / "independent_audit.json"]
    sources += [HERE.parent.parent / "circuit_kahypar/liberty.py"]
    sources += [OLD / "training" / f"R64_real_only_seed{s}.pt" for s in SEEDS]
    sources += [ACT / "training" / f"real_only_aug0_seed{s}.pt" for s in SEEDS]
    sources += [OLD / "training/R64_elda_stitch_seed0.pt", ACT / "training/elda_stitch_aug8_seed0.pt"]
    for pool_seed in POOL_SEEDS:
        folder = GRU / f"seed_{pool_seed}"
        ledger = read(folder / "all_attempts.json")
        sources += [folder / "all_attempts.json", folder / "best.pt", folder / "selected_checkpoint_exposure.json"]
        gpool, reasons = [], Counter()
        for r in ledger:
            p = folder / "attempts" / f"attempt_{int(r['attempt']):04d}" / "candidate.verify_only.v"
            try:
                if not (r.get("strict_pass") and r.get("yosys_valid")):
                    raise ValueError("strict_yosys_failed")
                module = read_module(p, known, sequential)
                if min(len(module["inputs"]), len(module["outputs"])) < 4:
                    raise ValueError("insufficient_bridge_ports")
                gpool.append({"path": str(p), "sha256": sha(p), "attempt": r["attempt"],
                              "generator_seed": pool_seed, "cell_count": module["instances"]})
            except (ValueError, FileNotFoundError) as e:
                reasons[str(e)] += 1
        assert len(gpool) >= 25
        exclusions.append({"generator_seed": pool_seed, "attempts": len(ledger),
                           "eligible": len(gpool), "excluded": dict(reasons)})
        for method, parent_pool in (("ELDA", epool), ("GRU_SD", gpool), ("Frequency", fpool)):
            chosen = random.Random(pool_seed).sample(parent_pool, 25)
            for r in chosen:
                assert sha(r["path"]) == r["sha256"]
                sources.append(Path(r["path"]))
            pools.append({"method": method, "pool_seed": pool_seed, "available_components": 25,
                          "parent_eligible_count": len(parent_pool), "selected": chosen})
    cfg = read(OLD / "dataset/frozen_protocol.json")
    protocol = {
        "created_utc": now(), "name": "GRU-SD downstream timing and activity, common25 pools",
        "exploratory_after_previous_results": True,
        "no_generator_training_or_sampling": True, "no_new_target_task": True,
        "GRU_model_selection": "Existing validation-NLL-selected extended checkpoints, all3 generator seeds retained",
        "pool_cap": 25, "pools": pools, "GRU_eligibility": exclusions,
        "eligibility": "Existing strict/Yosys pass, known combinational Liberty cells, >=4 input/output ports; identical parser. Pool25 fixed before labels.",
        "ELDA_parent": "Same103 label-blind size-feasible components used in original/cap39 studies",
        "Frequency_parent": "Same39 eligible frozen components as original downstream study",
        "augmentation": {**cfg["augmentation"], "seed": 20261025},
        "construction": "Same budget_recipe/stitch_graph; repeated ordered component tuples permitted with newly randomized interface wiring; unique WL fingerprints per pool, <=10000candidate assemblies. Reject overlaps with any existing real partition before labels. No label-based selection or failed-label replacement.",
        "implementation_revision": "v1 distinct-ordered-recipe rule exhausted GRU seed28 before any labels/fits; v1 code/protocol/build artifacts retained. Uniform repeated-tuples/unique-graphs rule for all methods.",
        "label": {"timing": "Original OpenSTA max PI-PO arrival, 0.02ns slew,5fF load,typical Liberty,no parasitics",
                  "activity": "Original4096 IID input vectors, settled zero-delay PO transition fraction; no prescribed-function correctness",
                  "activity_seed": "first16hex SHA256(gru-downstream-v1:20261028:sample_id)"},
        "predictor": cfg["predictor"], "real_budget": 64, "augmentation_per_pool": 256,
        "tasks": list(TASKS), "methods": list(METHODS), "pool_seeds": list(POOL_SEEDS),
        "predictor_seeds": list(SEEDS), "augmentation_per_batch_grid": list(COUNTS),
        "new_predictor_fits": 162,
        "additional_parity_fits": "Two5000-update original-data replays, timing/activity50%ELDA seed0; check parameter identity before main fits",
        "selection": "For each task/method choose ONE common ratio minimizing mean validation MAE across all3 pools x all3 predictor seeds; ties prefer50%,25%,75%. Per-fit checkpoint uses real validation only. Fixed5000 updates, batch16,81,521parameters.",
        "test_policy": "All162fits and both-task ratio selections frozen before any new test scoring. Retain all ratios/pools/seeds; no best-seed selection.",
        "controls": "Original real-only predictors reused,3seeds per task. ELDA/GRU/Frequency all newly fit under common25 protocol.",
        "primary_comparisons": "ELDA minus GRU_SD and ELDA minus Frequency on each task; real-only and GRU_SD minus Frequency also reported",
        "bootstrap": {"replicates": 5000, "seed": 20261028, "unit": "paired test families; additionally independently resample3pool blocks per method", "intervals": "95%marginal and98.75%Bonferroni for4primary contrasts", "limitations": "Fixed predictor seeds and selected ratios,3pools only; not all adaptive study/task uncertainty"},
        "limitations": ["Existing test256partitions/27families already observed in prior studies; not independent confirmation",
                        "Generator parameter counts/training exposure/implementation history unmatched",
                        "Equal available component counts do not equalize cell/depth/function distributions or actual used counts",
                        "ELDA/Frequency pool draws overlap; GRU pools are different training seeds; pool bootstrap is descriptive",
                        "No inference about prescribed functionality, routed timing, glitch power or general large-design scalability"],
        "source_sha256": {str(p): sha(p) for p in sorted(set(sources))},
        "small_status_user_update": "User reports strict/Yosys256/256; prior P1 artifacts unchanged here; not used by this study",
    }
    write(OUT / "frozen_protocol.json", protocol)
    status("protocol_frozen", planned_fits=162, planned_augmentations=2304)
    return protocol


def check():
    p = read(OUT / "frozen_protocol.json")
    for path, expected in p["source_sha256"].items():
        assert sha(path) == expected, ("Frozen source changed", path)
    return p


def build():
    protocol = check()
    if (OUT / "construction_audit.json").exists():
        a = read(OUT / "construction_audit.json")
        assert sha(OUT / "cohort.jsonl") == a["cohort_sha256"]
        return
    specs = load_specs()
    known, sequential = library_cells(LIBERTY)
    real_rows = [r for r in load_jsonl(OLD / "dataset/dataset.jsonl") if r["source"] == "real"]
    forbidden = {r["graph"]["structure_fingerprint"] for r in real_rows}
    all_rows, audits = [], []
    for entry in protocol["pools"]:
        method, seed = entry["method"], entry["pool_seed"]
        modules = []
        for c in entry["selected"]:
            m = read_module(c["path"], known, sequential)
            m["provenance"] = c
            modules.append(m)
        rng, used, seen = random.Random(20261025), set(), set()
        rows, rejections, attempt = [], [], 0
        while len(rows) < 256:
            assert attempt < 10000, (method,seed,"Unique-graph assembly limit reached")
            selected, trials = budget_recipe(modules, rng, protocol["augmentation"], set())
            sid = f"{method}_pool{seed}_{attempt:04d}"
            folder = OUT / "circuits" / sid
            folder.mkdir(parents=True, exist_ok=True)
            graph, recipe = stitch_graph(selected, folder / "design.v", specs, rng, 64)
            attempt += 1
            signature = graph["structure_fingerprint"]
            if signature in forbidden or signature in seen:
                rejections.append({"id": sid, "reason": "real_or_within_pool_WL_collision"})
                continue
            seen.add(signature)
            recipe["structural_sampling_trials"] = trials
            write(folder / "recipe.json", recipe)
            rows.append({"id": sid, "source": method, "method": method, "pool_seed": seed,
                         "split": "augmentation", "family": None, "netlist": str(folder / "design.v"),
                         "netlist_sha256": sha(folder / "design.v"), "recipe": str(folder / "recipe.json"), "graph": graph})
        components = Counter(c["path"] for r in rows for c in read(r["recipe"])["components"])
        audits.append({"method": method, "pool_seed": seed, "available_components": 25,
                       "used_components": len(components), "used_component_counts": dict(components),
                       "construction_attempts": attempt, "rejections": rejections, "accepted": len(rows),
                       "unique_graphs": len(seen), "cells_min": min(r["graph"]["globals"][0] for r in rows),
                       "cells_max": max(r["graph"]["globals"][0] for r in rows)})
        all_rows += rows
        status("building", completed_pools=len(audits), planned_pools=9)
        print({"constructed": method, "pool_seed": seed, "available": 25, "used": len(components)}, flush=True)
    dump_lines(OUT / "cohort.jsonl", all_rows)
    write(OUT / "construction_audit.json", {"pools": audits, "n": len(all_rows),
          "cohort_sha256": sha(OUT / "cohort.jsonl"), "protocol_sha256": sha(OUT / "frozen_protocol.json")})


def label_one(row):
    folder = OUT / "labels" / row["id"]
    identity = {"netlist_sha256": sha(row["netlist"]), "protocol_sha256": sha(OUT / "frozen_protocol.json")}
    path = folder / "labels.json"
    if path.exists():
        obj = read(path)
        assert obj["identity"] == identity
        return obj
    folder.mkdir(parents=True, exist_ok=True)
    timing = label_sta(Path(row["netlist"]), LIBERTY, folder / "timing")
    seed = int(hashlib.sha256(f"gru-downstream-v1:20261028:{row['id']}".encode()).hexdigest()[:16], 16)
    activity = simulate(Path(row["netlist"]), folder / "activity", seed=seed)
    obj = {"id": row["id"], "timing": timing, "activity": activity, "identity": identity}
    write(path, obj)
    return obj


def label(workers):
    check()
    if (OUT / "label_audit.json").exists():
        assert read(OUT / "label_audit.json")["dataset_sha256"] == sha(OUT / "dataset.jsonl")
        return
    rows = load_jsonl(OUT / "cohort.jsonl")
    labels, failures = {}, []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(label_one, r): r for r in rows}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                obj = f.result()
                labels[obj["id"]] = obj
                if obj["timing"]["status"] != "ok":
                    failures.append({"id": obj["id"], "reason": obj["timing"]})
            except Exception as e:
                failures.append({"id": futures[f]["id"], "reason": repr(e)})
            if i % 64 == 0 or i == len(rows):
                status("labeling", completed=i, planned=len(rows), failures=len(failures))
                print({"labeled": i, "planned": len(rows), "failures": len(failures)}, flush=True)
    if failures:
        write(OUT / "label_failures.json", failures)
        raise RuntimeError("Label failures retained; no replacement. See label_failures.json")
    assert len(labels) == 2304
    dump_lines(OUT / "dataset.jsonl", [{**r, **labels[r["id"]]} for r in rows])
    write(OUT / "label_audit.json", {"planned": 2304, "success_both_tasks": len(labels), "failures": failures,
          "dataset_sha256": sha(OUT / "dataset.jsonl"), "protocol_sha256": sha(OUT / "frozen_protocol.json")})
    status("labels_complete", n=len(labels))


def dataset(task, method, pool_seed):
    from train_downstream import tensors_from_rows
    if task == "activity":
        from activity_labels import data
        _, _, cells, pins, base, val, test, _ = data()
    else:
        main, cells, pins = tensors_from_rows(load_jsonl(OLD / "dataset/dataset.jsonl"), load_specs())
        real = sorted([r for r in main if r["split"] == "train"], key=lambda r: r["id"])
        base = real[:64]
        val = [r for r in main if r["split"] == "val"]
        test = [r for r in main if r["split"] == "test"]
    augmented = [r for r in load_jsonl(OUT / "dataset.jsonl") if r["method"] == method and r["pool_seed"] == pool_seed]
    adapted = [{**r, "max_arrival_ns": r["activity"]["toggle_fraction"] if task == "activity" else r["timing"]["max_arrival_ns"]} for r in augmented]
    aug, ac, ap = tensors_from_rows(adapted, load_specs())
    assert cells == ac and pins == ap
    assert len(base) == 64 and len(val) == 192 and len(test) == 256 and len(aug) == 256
    assert len({r["family"] for r in test}) == 27
    return cells, pins, base, val, test, aug


def fit_job(task, method, pool_seed, count, seed, parity=False):
    import numpy as np
    import torch
    from train_downstream import Predictor, pack, predict
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    path = OUT / "training" / (f"parity_{task}.pt" if parity else f"{task}_{method}_pool{pool_seed}_aug{count}_seed{seed}.pt")
    meta_path = path.with_suffix(".metadata.json")
    identity = {"protocol_sha256": sha(OUT / "frozen_protocol.json"), "dataset_sha256": sha(OUT / "dataset.jsonl")}
    if meta_path.exists():
        meta = read(meta_path)
        assert meta["identity"] == identity and meta["checkpoint_sha256"] == sha(path)
        return meta
    cells, pins, base, val, _, aug = dataset(task, method, pool_seed)
    if parity:
        if task == "activity":
            from activity_labels import data
            _,_,cells,pins,base,val,_,groups=data()
            aug=groups["elda_stitch"]
        else:
            from train_downstream import tensors_from_rows
            old_items,_,_=tensors_from_rows(load_jsonl(OLD/"dataset/dataset.jsonl"),load_specs())
            aug=[r for r in old_items if r["source"]=="elda_stitch"]
    cfg = read(OUT / "frozen_protocol.json")["predictor"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x, g = torch.cat([r["numeric"] for r in base]), torch.stack([r["globals"] for r in base])
    scalers = (x.mean(0), x.std(0, unbiased=False).clamp(min=.1), g.mean(0), g.std(0, unbiased=False).clamp(min=.1))
    ym, ys = float(np.mean([r["y"] for r in base])), max(float(np.std([r["y"] for r in base])), .01)
    model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
    assert sum(p.numel() for p in model.parameters()) == 81521
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    yval = np.asarray([r["y"] for r in val])
    best, best_step, best_state, trace = float("inf"), 0, None, []
    started = time.monotonic()
    for step in range(1, 5001):
        model.train()
        chosen = rng.choices(base, k=16-count) + rng.choices(aug, k=count)
        pred = model(pack(chosen, *scalers))
        target = torch.tensor([(r["y"]-ym)/ys for r in chosen])
        loss = torch.nn.functional.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % 250 == 0:
            value = float(np.abs(predict(model, val, scalers, ym, ys)-yval).mean())
            trace.append({"step": step, "validation_MAE": value, "seconds": time.monotonic()-started})
            if value < best:
                best, best_step = value, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    path.parent.mkdir(exist_ok=True)
    torch.save({"model": best_state, "scalers": scalers, "ymean": ym, "ystd": ys, "best_step": best_step,
                "config": cfg, "seed": seed, "task": task, "augmentation_per_batch": count}, path)
    write(path.with_suffix(".trace.json"), trace)
    meta = {"task": task, "method": method, "pool_seed": pool_seed, "seed": seed,
            "augmentation_per_batch": count, "validation_MAE": best, "selected_step": best_step,
            "training_seconds": time.monotonic()-started, "parameter_count": 81521, "updates": 5000,
            "checkpoint_path": str(path), "checkpoint_sha256": sha(path), "identity": identity}
    write(meta_path, meta)
    return meta


def train(workers):
    check()
    assert read(OUT / "label_audit.json")["success_both_tasks"] == 2304
    jobs = [(t,m,p,c,s) for t in TASKS for m in METHODS for p in POOL_SEEDS for c in COUNTS for s in SEEDS]
    # Alternating tasks makes progress visible without inspecting test outcomes.
    jobs.sort(key=lambda j: (j[2], j[3], j[4], j[1], j[0]))
    fits = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        parity=[]
        for task in TASKS:
            f=executor.submit(fit_job,task,"ELDA",POOL_SEEDS[0],8,0,True)
            meta=f.result()
            import torch
            original=OLD/"training/R64_elda_stitch_seed0.pt" if task=="timing" else ACT/"training/elda_stitch_aug8_seed0.pt"
            a=torch.load(original,map_location="cpu",weights_only=False)
            b=torch.load(meta["checkpoint_path"],map_location="cpu",weights_only=False)
            difference=max(float((a["model"][k]-b["model"][k]).abs().max()) for k in a["model"])
            assert difference<1e-7 and a["best_step"]==b["best_step"],(task,difference)
            parity.append({"task":task,"max_parameter_difference":difference,"same_selected_step":True,"steps":5000})
        write(OUT/"parity_check.json",{"passed":True,"checks":parity})
        futures = [executor.submit(fit_job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            meta = f.result()
            fits.append(meta)
            status("training", completed=i, planned=len(jobs), last_fit={k:meta[k] for k in ("task","method","pool_seed","seed","augmentation_per_batch")})
            print({"fit_completed": i, "planned": len(jobs), **meta}, flush=True)
    selected, grid = [], []
    for t in TASKS:
        for m in METHODS:
            options = []
            for c in COUNTS:
                part = [r for r in fits if (r["task"],r["method"],r["augmentation_per_batch"]) == (t,m,c)]
                assert len(part) == 9
                options.append({"task":t,"method":m,"augmentation_per_batch":c,"validation_MAE":sum(r["validation_MAE"] for r in part)/9})
            grid += options
            selected.append(min(options, key=lambda r:(r["validation_MAE"],TIES[r["augmentation_per_batch"]])))
    write(OUT / "validation_selection.json", {"created_utc":now(),"all162_fits_complete":True,
          "test_scored":False,"fits":sorted(fits,key=lambda r:r["checkpoint_path"]),"grid":grid,"selected":selected})
    status("validation_selected", completed=162)


def load_predictor(path, cells, pins, items):
    import torch
    from train_downstream import Predictor, predict
    obj = torch.load(path, map_location="cpu", weights_only=False)
    cfg = obj["config"]
    model = Predictor(len(cells), len(pins), cfg["hidden"], cfg["layers"])
    model.load_state_dict(obj["model"])
    return predict(model, items, obj["scalers"], obj["ymean"], obj["ystd"])


def evaluate():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    protocol=check()
    selection=read(OUT / "validation_selection.json")
    assert selection["all162_fits_complete"]
    selected={(r["task"],r["method"]):r["augmentation_per_batch"] for r in selection["selected"]}
    errors, predictions, per_seed = {}, [], []
    for task in TASKS:
        cells,pins,_,_,test,_=dataset(task,"ELDA",POOL_SEEDS[0])
        y=np.asarray([r["y"] for r in test])
        scale=1000. if task=="timing" else 1.
        for fit in (r for r in selection["fits"] if r["task"]==task):
            assert sha(fit["checkpoint_path"])==fit["checkpoint_sha256"]
            values=load_predictor(fit["checkpoint_path"],cells,pins,test)
            err=np.abs(values-y)*scale
            key=(task,fit["method"],fit["pool_seed"],fit["augmentation_per_batch"],fit["seed"])
            errors[key]=err
            per_seed.append({k:fit[k] for k in ("task","method","pool_seed","augmentation_per_batch","seed","validation_MAE","selected_step")}|{"MAE":float(err.mean()),"unit":"ps" if task=="timing" else "fraction","selected_ratio":fit["augmentation_per_batch"]==selected[task,fit["method"]]})
            for r,v in zip(test,values):
                predictions.append({"task":task,"method":fit["method"],"pool_seed":fit["pool_seed"],"count":fit["augmentation_per_batch"],"seed":fit["seed"],"id":r["id"],"family":r["family"],"target":r["y"],"prediction":float(v)})
        baseline=[]
        for seed in SEEDS:
            path=OLD/"training"/f"R64_real_only_seed{seed}.pt" if task=="timing" else ACT/"training"/f"real_only_aug0_seed{seed}.pt"
            values=load_predictor(path,cells,pins,test)
            baseline.append(np.abs(values-y)*scale)
            for r,v in zip(test,values):
                predictions.append({"task":task,"method":"Real_only","pool_seed":0,"count":0,"seed":seed,"id":r["id"],"family":r["family"],"target":r["y"],"prediction":float(v)})
        errors[task,"Real_only"]=np.asarray(baseline)
    write_csv(OUT/"test_predictions.csv",predictions)
    write_csv(OUT/"per_seed.csv",per_seed)
    summary, per_pool, contrasts=[],[],[]
    for task in TASKS:
        _,_,_,_,test,_=dataset(task,"ELDA",POOL_SEEDS[0])
        families=np.asarray([r["family"] for r in test])
        fnames=sorted(set(families))
        indices=[np.flatnonzero(families==f) for f in fnames]
        counts=np.asarray([len(i) for i in indices])
        draws=np.random.default_rng(20261028).integers(0,len(fnames),(5000,len(fnames)))
        pools_draw=np.random.default_rng(20261029).integers(0,3,(5000,3))
        other_pools_draw=np.random.default_rng(20261030).integers(0,3,(5000,3))
        selected_errors={}
        for method in METHODS:
            c=selected[task,method]
            selected_errors[method]=np.asarray([[errors[task,method,p,c,s] for s in SEEDS] for p in POOL_SEEDS])
            for count in COUNTS:
                a=np.asarray([[errors[task,method,p,count,s].mean() for s in SEEDS] for p in POOL_SEEDS])
                summary.append({"task":task,"method":method,"augmentation_percent":count*100/16,"selected_on_validation":count==c,"MAE_mean":float(a.mean()),"predictor_seed_SD_of_pool_means":float(a.mean(0).std(ddof=1)),"pool_SD_of_seed_means":float(a.mean(1).std(ddof=1)),"unit":"ps" if task=="timing" else "fraction","pools":3,"predictor_seeds":3})
                for p,part in zip(POOL_SEEDS,a):
                    per_pool.append({"task":task,"method":method,"pool_seed":p,"augmentation_percent":count*100/16,"selected_on_validation":count==c,"MAE_mean":float(part.mean()),"predictor_seed_SD":float(part.std(ddof=1))})
        base=errors[task,"Real_only"]
        selected_errors["Real_only"]=np.repeat(base[None,:,:],3,axis=0)
        summary.append({"task":task,"method":"Real_only","augmentation_percent":0,"selected_on_validation":True,"MAE_mean":float(base.mean()),"predictor_seed_SD_of_pool_means":float(base.mean(1).std(ddof=1)),"pool_SD_of_seed_means":0.,"unit":"ps" if task=="timing" else "fraction","pools":1,"predictor_seeds":3})
        for first,other in (("ELDA","GRU_SD"),("ELDA","Frequency"),("ELDA","Real_only"),("GRU_SD","Frequency"),("GRU_SD","Real_only")):
            a,b=selected_errors[first],selected_errors[other]
            delta=(a-b).mean(1) # pool x test partition; predictor seeds fixed and averaged
            sums=np.stack([delta[:,ix].sum(1) for ix in indices],axis=1)
            family=sums.mean(0)[draws].sum(1)/counts[draws].sum(1)
            a_sums=np.stack([a.mean(1)[:,ix].sum(1) for ix in indices],axis=1)
            b_sums=np.stack([b.mean(1)[:,ix].sum(1) for ix in indices],axis=1)
            resampled=a_sums[pools_draw].mean(1)-b_sums[other_pools_draw].mean(1)
            pool_family=resampled[np.arange(5000)[:,None],draws].sum(1)/counts[draws].sum(1)
            lo,hi=np.quantile(family,[.025,.975]);plo,phi=np.quantile(pool_family,[.025,.975])
            alo,ahi=np.quantile(pool_family,[.00625,.99375])
            contrasts.append({"task":task,"contrast":first+" minus "+other,"primary":first=="ELDA" and other in ("GRU_SD","Frequency"),"point_difference":float(delta.mean()),"reduction_percent":float(-100*delta.mean()/b.mean()),"family_CI95_low":float(lo),"family_CI95_high":float(hi),"pool_family_CI95_low":float(plo),"pool_family_CI95_high":float(phi),"pool_family_CI98p75_low":float(alo),"pool_family_CI98p75_high":float(ahi),"improved_pool_blocks":int((a.mean((1,2))<b.mean((1,2))).sum()),"improved_predictor_seeds_after_pool_mean":int((a.mean((0,2))<b.mean((0,2))).sum()),"unit":"ps" if task=="timing" else "fraction","families":27,"samples":256})
    write_csv(OUT/"summary.csv",summary)
    write_csv(OUT/"per_pool.csv",per_pool)
    write_csv(OUT/"paired_comparisons.csv",contrasts)
    write(OUT/"evaluation_identity.json",{"protocol_sha256":sha(OUT/"frozen_protocol.json"),"selection_sha256":sha(OUT/"validation_selection.json"),"all162_fits_complete_before_test":True,"predictions":len(predictions),"all_ratios_pools_seeds_retained":True})
    status("evaluated", fits=162)


def audit():
    import numpy as np
    protocol=check()
    construction=read(OUT/"construction_audit.json")
    label_audit=read(OUT/"label_audit.json")
    assert construction["n"]==2304 and label_audit["success_both_tasks"]==2304
    assert sha(OUT/"cohort.jsonl")==construction["cohort_sha256"]
    assert sha(OUT/"dataset.jsonl")==label_audit["dataset_sha256"]
    selection=read(OUT/"validation_selection.json")
    assert len(selection["fits"])==162 and len(selection["selected"])==6
    for fit in selection["fits"]:
        assert sha(fit["checkpoint_path"])==fit["checkpoint_sha256"]
        trace=read(Path(fit["checkpoint_path"]).with_suffix(".trace.json"))
        best=min(trace,key=lambda r:r["validation_MAE"])
        assert len(trace)==20 and trace[-1]["step"]==5000
        assert best["step"]==fit["selected_step"] and best["validation_MAE"]==fit["validation_MAE"]
    specs=load_specs();known,seq=library_cells(LIBERTY)
    for r in load_jsonl(OUT/"dataset.jsonl"):
        assert sha(r["netlist"])==r["netlist_sha256"]
        recipe=read(r["recipe"])
        assert recipe["netlist_sha256"]==r["netlist_sha256"]
        assert all(sha(c["path"])==c["sha256"] for c in recipe["components"])
        lines=(OUT/"labels"/r["id"]/"activity/responses.hex").read_text().splitlines()
        from activity_labels import count_responses
        rebuilt=count_responses(lines,r["activity"]["outputs"])
        assert rebuilt["transitions"]==r["activity"]["transitions"] and rebuilt["toggle_fraction"]==r["activity"]["toggle_fraction"]
    with (OUT/"test_predictions.csv").open() as f: predictions=list(csv.DictReader(f))
    with (OUT/"summary.csv").open() as f: summary=list(csv.DictReader(f))
    for row in summary:
        selected=[r for r in predictions if r["task"]==row["task"] and r["method"]==row["method"] and int(r["count"])*100/16==float(row["augmentation_percent"])]
        expected=(3 if row["method"]=="Real_only" else 9)*256
        assert len(selected)==expected
        scale=1000 if row["task"]=="timing" else 1
        value=np.mean([abs(float(r["prediction"])-float(r["target"]))*scale for r in selected])
        assert abs(value-float(row["MAE_mean"]))<1e-10
    write(OUT/"independent_audit.json",{"passed":True,"all162_fits_retained":True,"validation_best_checked":True,"all2304_netlists_and_components_hashed":True,"all_activity_counts_independently_rebuilt":True,"summary_rebuilt_from_saved_predictions":True,"original_frozen_sources_unchanged":True,"semantic_scope":"downstream utility under common25 eligibility; not capacity-matched architecture causality"})
    status("audit_passed",fits=162)


def plot():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (OUT/"summary.csv").open() as f: rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    names=("Real_only","Frequency","GRU_SD","ELDA")
    colors=("#8c8c8c","#aa759f","#e49c36","#147f83")
    for ax,task in zip(axes,TASKS):
        chosen=[next(r for r in rows if r["task"]==task and r["method"]==name and r["selected_on_validation"]=="True") for name in names]
        scale=100 if task=="activity" else 1
        means=[float(r["MAE_mean"])*scale for r in chosen]
        sd=[float(r["predictor_seed_SD_of_pool_means"])*scale for r in chosen]
        ax.bar(range(4),means,yerr=sd,color=colors,capsize=3)
        ax.set_xticks(range(4),["Real only","Frequency","GRU-SD","ELDA"])
        ax.set_ylabel("Timing MAE (ps)" if task=="timing" else "PO activity MAE (percentage points)")
        for i,v in enumerate(means):ax.text(i,v+sd[i]+max(means)*.025,f"{v:.2f}",ha="center")
        ax.set_ylim(0,max(v+s for v,s in zip(means,sd))*1.25)
        ax.set_title(task.capitalize()+": validation-selected ratio")
    fig.suptitle("Common25 component pools,3 pool blocks,3 predictor seeds\nBars: mean MAE; error bars: predictor-seed SD after averaging pools")
    fig.tight_layout()
    fig.savefig(OUT/"gru_downstream.pdf",bbox_inches="tight")
    fig.savefig(OUT/"gru_downstream.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("freeze","build","label","train","evaluate","audit","plot","pipeline"))
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.action=="pipeline":
        freeze();build();label(args.workers);train(args.workers);evaluate();audit();plot();status("complete",fits=162,figure_visually_reviewed=False)
    elif args.action=="label":label(args.workers)
    elif args.action=="train":train(args.workers)
    else:globals()[args.action]()


if __name__=="__main__":
    main()
