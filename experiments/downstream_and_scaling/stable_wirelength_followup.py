"""Fixed four-placement mean labels after identifier-sensitivity diagnosis.

Every method and real split receives the same four unseen renaming seeds.
Mean HPWL is a new controlled placement target, not routed wirelength or the
best observed placement. Original labels/results remain separately archived.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import sequential_wirelength_followup as original
import placement_downstream as pd
from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl

SOURCE = original.OUT
OUT = HERE / "run_20261103_sequential_wirelength_mean4"
GROUPS = ("real_only", "frequency_all", "elda_all", "frequency_256", "elda_256", "extra_real")
SEEDS = (101, 102, 103, 104)


def freeze():
    protocol = {
        "study": "Mean-of-four placement HPWL labels", "exploratory": True,
        "prior_observation": "Original outcomes and three identifier-renaming sensitivity cases observed. All-sequential pool coverage observed; no mean4 predictor outcomes observed before freeze.",
        "motivation": "Single-run labels vary under logically irrelevant identifier renaming. Estimate mean placement HPWL using four fixed fresh renaming seeds, equally for all real/generated rows. Do not choose minimum or best seeds.",
        "label": "Arithmetic mean internal/total HPWL over seeds101..104. Each seed consistently renames every signal and instance; topology and frozen predictor graph must remain exactly identical. Original placement settings unchanged.",
        "seeds": list(SEEDS), "groups": list(GROUPS), "augmentation_per_batch_grid": [4,8,12],
        "predictor": read(SOURCE / "frozen_protocol.json")["predictor"], "parameter_count_expected":81521,
        "selection": "Same original real validation set, mean-of-four labels. Same 25/50/75% ratios, 5000 updates and three training seeds for every group. Freeze validation choices before scoring both test cohorts.",
        "test_cohorts": "Previously observed, deduplicated250-case cohort plus192 newly exported partitions from19 held-out families. New partitions share the existing held-out population; no new-family confirmation claim.",
        "sources_sha256": {str(p):sha(p) for p in [Path(__file__), SOURCE/"dataset.jsonl",SOURCE/"pool_ids.json",SOURCE/"cohort.json",SOURCE/"additional_cohort/dataset.jsonl",HERE/"placement_downstream.py",HERE/"train_downstream.py"]},
        "limitations": ["Definition is expected heuristic-placement HPWL under identifier perturbations; no CTS/routing.","Four placements reduce sampling variability but do not eliminate it.","Protocol revision motivated by previously observed labels; exploratory comparison."],
    }
    target=OUT/"frozen_protocol.json"
    if target.exists():assert read(target)==protocol,"Mean4 protocol/source changed"
    else:write(target,protocol)


def label_one(row):
    folder=OUT/"labels"/row["id"];folder.mkdir(parents=True,exist_ok=True)
    target=folder/"label.json";identity={"netlist_sha256":sha(row["netlist"]),"protocol_sha256":sha(OUT/"frozen_protocol.json")}
    if target.exists():
        record=read(target);assert record["input_identity"]==identity;return {**row,**record}
    specs=original.load_specs();text=Path(row["netlist"]).read_text();first=text[:text.index("endmodule")+len("endmodule")]
    _,_,ins,outs,cells=original.old.parse_module(first,specs)
    values=[]
    for seed in SEEDS:
        rng=random.Random(seed);names=sorted({n for _,_,cs in cells for n in cs.values() if re.fullmatch(r"\w+",n)})
        order=list(range(len(names)));rng.shuffle(order);rename={n:f"audit_net_{i}" for n,i in zip(names,order)}
        order=list(range(len(cells)));rng.shuffle(order);rename.update({inst:f"audit_cell_{i}" for (_,inst,_),i in zip(cells,order)})
        renamed=re.sub(r"\b\w+\b",lambda m:rename.get(m[0],m[0]),text)
        _,_,ni,no,nc=original.old.parse_module(renamed[:renamed.index("endmodule")+len("endmodule")],specs)
        assert original.old.graph_features(ni,no,nc,specs)==row["graph"],"Perturbation changed graph"
        net=folder/f"seed{seed}.v";net.write_text(renamed)
        tcl=pd.PLACE_TCL.format(platform=pd.PLATFORM,netlist=net.resolve()).split("source "+str(pd.PLATFORM)+"/setRC.tcl")[0]+"exit\n"
        script=folder/f"seed{seed}.tcl";script.write_text(tcl)
        proc=subprocess.run([pd.OPENROAD,"-no_init","-threads","1","-exit",str(script.resolve())],capture_output=True,text=True,timeout=120)
        log=proc.stdout+proc.stderr;script.with_suffix(".log").write_text(log)
        assert not proc.returncode and "[ERROR" not in log,(row["id"],seed)
        values.append({"seed":seed,**{key:float(re.search(r"^"+token+r" (\S+)$",log,re.M)[1]) for key,token in [("internal_hpwl_um","ELDA_INTERNAL_HPWL_UM"),("total_hpwl_um","ELDA_TOTAL_HPWL_UM")]}})
    record={"input_identity":identity,"placement_samples":values,**{key:sum(v[key] for v in values)/len(values) for key in ["internal_hpwl_um","total_hpwl_um"]}}
    write(target,record);return {**row,**record}


def label(workers):
    freeze()
    for name in ["pool_ids.json","cohort.json"]:shutil.copy2(SOURCE/name,OUT/name)
    (OUT/"additional_cohort").mkdir(exist_ok=True)
    main_rows=load_jsonl(SOURCE/"dataset.jsonl");fresh=load_jsonl(SOURCE/"additional_cohort/dataset.jsonl");rows=main_rows+fresh
    result,failures={},{}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(label_one,r):r["id"] for r in rows}
        for future in as_completed(futures):
            try:result[futures[future]]=future.result()
            except Exception as exc:failures[futures[future]]=repr(exc)
            if (len(result)+len(failures))%200==0:write(OUT/"STATUS.json",{"stage":"labeling","completed":len(result),"failed":len(failures),"planned":len(rows)})
    write(OUT/"label_failures.json",failures);assert not failures,"Review failed labels before fitting"
    for part,dest in [(main_rows,OUT/"dataset.jsonl"),(fresh,OUT/"additional_cohort/dataset.jsonl")]:
        with dest.open("w") as handle:
            for row in part:handle.write(json.dumps(result[row["id"]])+"\n")
    write(OUT/"label_audit.json",{"dataset_sha256":sha(OUT/"dataset.jsonl"),"rows":len(rows),"placements":len(rows)*4,"failures":0,"all_predictor_graphs_preserved":True})
    write(OUT/"STATUS.json",{"stage":"labels_complete","rows":len(rows)})


def configure():
    original.OUT=OUT
    pd.OUT,pd.TASKS,pd.GROUPS,pd.data,pd.freeze=OUT,original.TASKS,GROUPS,original.data,freeze


def main():
    parser=argparse.ArgumentParser();parser.add_argument("command",choices=("label","fit","evaluate","run"));parser.add_argument("--workers",type=int,default=12);args=parser.parse_args()
    if args.command in ["label","run"]:label(args.workers)
    configure()
    if args.command in ["fit","run"]:pd.fit_all(args.workers)
    if args.command in ["evaluate","run"]:
        pd.evaluate()
        import evaluate_additional_sequential as fresh_eval
        fresh_eval.PARENT,fresh_eval.OUT=OUT,OUT/"additional_cohort"
        fresh_eval.evaluate()


if __name__=="__main__":main()
