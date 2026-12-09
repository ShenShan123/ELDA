"""Fix two structure-overlapping extra-real controls before test evaluation."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl, load_specs
from train_downstream import tensors_from_rows, fit_gnn, fit_ridge, predict, select_unique_extra


def job(budget, seed):
    torch.set_num_threads(2)
    root = HERE / "run_20261025"
    items, cells, pins = tensors_from_rows(load_jsonl(root / "dataset/dataset.jsonl"), load_specs())
    real = sorted([r for r in items if r["split"] == "train"], key=lambda r: r["id"])
    validation, test = [r for r in items if r["split"] == "val"], [r for r in items if r["split"] == "test"]
    extra = select_unique_extra(real)
    assert len(extra) == 256
    out = root / "training"
    config = read(root / "dataset/frozen_protocol.json")["predictor"]
    if seed == -1:
        pred = fit_ridge(real[:budget], extra)(test)
        meta = {"training_seconds": None, "parameter_count": len(real[0]["simple"]) + 1}
        model_name = "Ridge"
    else:
        model, scales, ym, ys, meta = fit_gnn(real[:budget], extra, validation, config, len(cells), len(pins), seed,
                                            out / f"R{budget}_extra_real_deduplicated_seed{seed}.pt")
        pred = predict(model, test, scales, ym, ys)
        model_name = "PinGNN"
    return {"budget": budget, "model": model_name, "seed": seed, "predictions": pred.tolist(), "metadata": meta,
            "extra_real_ids": [r["id"] for r in extra], "test_ids": [r["id"] for r in test]}


if __name__ == "__main__":
    records = []
    # Only the extra-real arm is refit; the test scores have not been inspected.
    with ProcessPoolExecutor(max_workers=3) as executor:
        jobs = [executor.submit(job, budget, seed) for budget in (64, 256) for seed in (-1, 0, 1, 2)]
        for future in as_completed(jobs):
            r = future.result()
            records.append(r)
            print(json.dumps({k: r[k] for k in ("budget", "model", "seed", "metadata")}), flush=True)
    root = HERE / "run_20261025"
    write(root / "training/extra_real_corrected_pending.json", {"records": records, "test_ids": records[0]["test_ids"],
         "dataset_sha256": sha(root / "dataset/dataset.jsonl"),
         "reason": "Replace two extra-real samples with WL fingerprints present in the 256-sample base; performed before test-score evaluation. Other arms unchanged."})
