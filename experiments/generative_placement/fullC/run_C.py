#!/usr/bin/env python3
"""Study C runner (C_PROTOCOL.md): seed-2 fine-tuning for the four pilot arms (same data and settings as the pilot), then
guided-sampling evaluation of all 13 models (pretrained + 4 arms x seeds 0,1,2) on the 28 test designs, then DREAMPlace.
GPUs 2 and 4 only. Training: one job per GPU (>= 27 GB free). Evaluation: two jobs per GPU (>= 12 GB free).
Usage: run_C.py train | eval | handoff"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[0] / "pilot"
REPO = HERE.parents[0] / "chipdiffusion"
PY = str(HERE.parents[0] / "env/chipdiff/bin/python")
CKPT = "/path/to/chipdiffusion_workspace/chipdiffusion_assets/pretrained/large-v2/large-v2.ckpt"
ARMS, STEPS = ("real_only", "elda", "extra_real", "synthetic"), 5000
RUNS = HERE / "runs"
TASK = "C_test"


def free_mb(gpu):
    return int(subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))


def run_queue(jobs, slots, min_free):
    q = queue.Queue(); [q.put(j) for j in jobs]
    def worker(gpu):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            if (job["dir"] / "done.json").exists():
                continue
            while free_mb(gpu) < min_free:
                time.sleep(60)
            job["dir"].mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4", PYTHONPATH=".")
            t0 = time.time()
            with open(job["dir"] / "log.txt", "a") as log:
                rc = subprocess.run(job["cmd"], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            ok = rc == 0 and job["check"]()
            (job["dir"] / ("done.json" if ok else "failed.json")).write_text(json.dumps(dict(gpu=gpu, rc=rc, seconds=time.time() - t0)))
            print(job["name"], "ok" if ok else f"FAILED rc={rc}", round(time.time() - t0), flush=True)
            time.sleep(90)  # let memory settle before the next start on this GPU
    ts = [threading.Thread(target=worker, args=(g,)) for g in slots]
    [t.start() for t in ts]; [t.join() for t in ts]


def model_ckpts():
    out = {"pretrained": CKPT}
    for seed in (0, 1, 2):
        root = PILOT / "runs" if seed < 2 else RUNS
        for arm in ARMS:
            ck = root / f"train_{arm}_s{seed}" / f"pilot_{arm}.ft.{seed}" / "latest.ckpt"
            if ck.exists():
                out[f"{arm}_s{seed}"] = str(ck)
    return out


def build_test_task():
    folder = REPO / "datasets/graph" / TASK
    if folder.exists():
        return
    folder.mkdir(parents=True)
    tests = json.loads((HERE / "selection_test.json").read_text())["groups"]["test"]
    manifest = []
    for i, d in enumerate(tests):
        src = HERE / "graphs/test" / d["design"]
        for kind in ("graph", "output"):
            (folder / f"{kind}{i}.pickle").symlink_to(src / f"{kind}0.pickle")
        manifest.append(dict(index=i, split="val", source=str(src), design=d["design"], family=d["family"]))
    (folder / "config.yaml").write_text(f"train_samples: 0\nval_samples: {len(tests)}\nscale: 1\n")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("train", "eval"))
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    if a.stage == "train":
        jobs = []
        for arm in ARMS:
            d = RUNS / f"train_{arm}_s2"; run_dir = d / f"pilot_{arm}.ft.2"
            cmd = [PY, "diffusion/train_graph.py", "method=ft", f"task=pilot_{arm}", "mode@_global_=finetune",
                   f"from_checkpoint={CKPT}", f"log_dir={d}", f"train_steps={STEPS}", "print_every=500",
                   "eval_every=1000000000", "logger.wandb=False", "seed=2"]
            check = lambda d=d, run_dir=run_dir: ("successfully loaded state dict for model" in (d / "log.txt").read_text()
                                                  and (run_dir / "latest.ckpt").exists())
            jobs.append(dict(name=f"train {arm} s2", dir=d, cmd=cmd, check=check))
        run_queue(jobs, slots=(2, 4), min_free=27000)
    else:
        build_test_task()
        n = len(json.loads((HERE / "selection_test.json").read_text())["groups"]["test"])
        jobs = []
        for name, ck in model_ckpts().items():
            d = RUNS / f"eval_{name}"
            cmd = [PY, "diffusion/eval.py", "method=eval_guided", f"task={TASK}", f"from_checkpoint={ck}", f"log_dir={d}",
                   f"num_output_samples={n}", "logger.wandb=False", "seed=300"]
            check = lambda d=d: ("successfully loaded state dict for model" in (d / "log.txt").read_text()
                                 and len(list(d.rglob("sample*.pkl"))) == n)
            jobs.append(dict(name=f"eval {name}", dir=d, cmd=cmd, check=check))
        run_queue(jobs, slots=(2, 2, 4, 4), min_free=12000)


if __name__ == "__main__":
    main()
