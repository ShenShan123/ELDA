#!/usr/bin/env python3
"""Batch OpenROAD placement (placement only) for the ChipDiffusion pilot.
Usage: place.py JOBS.json LOG.jsonl [--workers 12] [--threads 4]
JOBS.json: list of {name, netlist, top, out}. Writes out/{placed.def, placement_dump.txt, run.tcl, log.txt, stats.json}.
Settings are fixed for every source (UTIL 0.6, DENSITY 0.7, pin seed 1)."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
TEMPLATE = (HERE / "place_template.tcl").read_text()
UTIL, DENSITY, SEED = 0.6, 0.7, 1


def run(job, threads, timeout=7200):
    out = Path(job["out"]); out.mkdir(parents=True, exist_ok=True)
    stats = out / "stats.json"
    if stats.exists() and json.loads(stats.read_text()).get("status") == "ok":
        return json.loads(stats.read_text())
    tcl = TEMPLATE
    for k, v in dict(NETLIST=job["netlist"], TOP=job["top"], OUTDIR=str(out), UTIL=UTIL, DENSITY=DENSITY, SEED=SEED).items():
        tcl = tcl.replace("{" + k + "}", str(v))
    (out / "run.tcl").write_text(tcl)
    begin = time.time()
    try:
        # OpenROAD's placer spawns OpenMP threads beyond -threads; cap them so the shared machine is not overloaded.
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        p = subprocess.run(["nice", "-n", "10", "/usr/bin/openroad", "-no_init", "-threads", str(threads), "-exit", str(out / "run.tcl")],
                           capture_output=True, text=True, timeout=timeout, env=env)
        log = p.stdout + p.stderr
        status = "ok" if "ELDA_PLACE_DONE" in log and (out / "placement_dump.txt").exists() else "failed"
    except subprocess.TimeoutExpired as e:
        log, status = str(e), "timeout"
    (out / "log.txt").write_text(log)
    st = dict(name=job["name"], status=status, seconds=time.time() - begin)
    m = re.search(r"ELDA_FLOOR core_side=(\S+) space=(\S+) die=(\S+) ios=(\d+) cell_area_um2=(\S+) insts=(\d+)", log)
    if m:
        st.update(core_side_um=float(m[1]), die_um=float(m[3]), ios=int(m[4]), cell_area_um2=float(m[5]), insts=int(m[6]))
    hp = re.findall(r"HPWL:?\s+([\d.]+)\s*u", log)
    if hp:
        st["detailed_placement_hpwl_um"] = float(hp[-1])
    stats.write_text(json.dumps(st, indent=1))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("log")
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs).read_text())
    with ThreadPoolExecutor(a.workers) as ex, open(a.log, "a") as log:
        for f in as_completed([ex.submit(run, j, a.threads) for j in jobs]):
            r = f.result(); log.write(json.dumps(r) + "\n"); log.flush()
            print(r["name"], r["status"], round(r["seconds"]), flush=True)


if __name__ == "__main__":
    main()
