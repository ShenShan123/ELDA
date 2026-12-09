"""Label and evaluate the fresh, fixed sequential partition cohort."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import sequential_wirelength_followup as follow
from audit_frozen import read, sha, write, write_csv
from build_downstream import load_jsonl, load_specs

PARENT = follow.OUT
OUT = PARENT / "additional_cohort"


def label(workers):
    rows = load_jsonl(OUT / "rows.jsonl")
    follow.OUT = OUT
    labels, failures = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(follow.label_one, {**r, "source": "fresh"}): r["id"] for r in rows}
        for future in as_completed(futures):
            try:
                row = future.result()
                labels[row["id"]] = {**row, "source": "real"}
            except Exception as exc:
                failures[futures[future]] = repr(exc)
    write(OUT / "label_failures.json", failures)
    assert not failures, "Review failed placements before evaluating"
    with (OUT / "dataset.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(labels[row["id"]]) + "\n")
    follow.OUT = PARENT
    write(OUT / "STATUS.json", {"stage": "labeled", "rows": len(labels), "failures": 0})
    print("Labeled fresh cohort:", len(labels), flush=True)


def evaluate():
    import numpy as np
    import torch
    from train_downstream import Predictor, tensors_from_rows, predict
    torch.set_num_threads(2)
    rows = load_jsonl(OUT / "dataset.jsonl")
    task = "internal_hpwl_um"
    test, cells, pins = tensors_from_rows([{**r, "max_arrival_ns": r[task]} for r in rows], load_specs())
    y = np.asarray([r["y"] for r in test])
    config = read(PARENT / "frozen_protocol.json")["predictor"]
    choice = read(PARENT / "validation_selection.json")
    predictions, summary, errors = [], [], {}
    for selected in choice["selected"]:
        assert selected["task"] == task
        group, count = selected["group"], selected["augmentation_per_batch"]
        maes, r2s, seed_errors = [], [], []
        for seed in follow.old.SEEDS:
            path = PARENT / "training" / task / f"R64_{group}_aug{count}_seed{seed}.pt"
            assert sha(path) == read(path.with_suffix(".metadata.json"))["checkpoint_sha256"]
            obj = torch.load(path, map_location="cpu", weights_only=False)
            model = Predictor(len(cells), len(pins), config["hidden"], config["layers"])
            model.load_state_dict(obj["model"])
            p = predict(model, test, obj["scalers"], obj["ymean"], obj["ystd"])
            seed_errors.append(np.abs(p-y))
            maes.append(float(np.abs(p-y).mean()))
            r2s.append(float(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)))
            predictions.extend({"group": group, "seed": seed, "id": r["id"], "family": r["family"],
                                "target": r["y"], "prediction": float(v)} for r,v in zip(test,p))
        errors[group] = np.mean(seed_errors,axis=0)
        summary.append({"group":group,"augmentation_per_batch":count,"MAE_mean":float(np.mean(maes)),
                        "MAE_seed_SD":float(np.std(maes,ddof=1)),"R2_mean":float(np.mean(r2s))})
    base = next(r["MAE_mean"] for r in summary if r["group"]=="real_only")
    for row in summary:
        row["MAE_reduction_vs_real_only_percent"] = 100*(1-row["MAE_mean"]/base)
    comparisons = []
    fam = np.asarray([r["family"] for r in test])
    for group,ref in [("elda_all","real_only"),("elda_all","frequency_all"),("elda_all","elda_pi"),
                      ("elda_256","frequency_256"),("elda_256","extra_real")]:
        if group not in errors or ref not in errors:
            continue
        delta=errors[group]-errors[ref]
        sums=np.asarray([delta[fam==f].sum() for f in sorted(set(fam))]);sizes=np.asarray([sum(fam==f) for f in sorted(set(fam))])
        ix=np.random.default_rng(20261103).integers(len(sizes),size=(10000,len(sizes)))
        boot=sums[ix].sum(1)/sizes[ix].sum(1)
        comparisons.append({"group":group,"reference":ref,"MAE_delta":float(delta.mean()),
                            "conditional_family_bootstrap_95CI":np.quantile(boot,[.025,.975]).tolist()})
    write_csv(OUT/"summary.csv",summary)
    write_csv(OUT/"test_predictions.csv",predictions)
    write(OUT/"comparisons.json",{"scope":"Fixed observed three training seeds; bootstrap over fresh cohort families. Original validation selects all checkpoints; no fresh-cohort selection.","rows":len(test),"families":len(set(fam)),"comparisons":comparisons})
    write(OUT/"STATUS.json",{"stage":"complete","rows":len(test),"dataset_sha256":sha(OUT/"dataset.jsonl"),"selection_sha256":sha(PARENT/"validation_selection.json")})
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("label","evaluate"))
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if args.command=="label":label(args.workers)
    else:evaluate()
