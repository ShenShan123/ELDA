#!/usr/bin/env python3
"""Study C stage 3: DREAMPlace hand-off (handoff_C.py) for every evaluated model and test design, CPU only.
Sample files sample{idx}.pkl use the C_test dataset index (0..27); C_test/manifest.json maps index -> design.
Modes per (model, design): lgdp, gp. Once per design: random, reference. Resumable.
Usage: run_handoff_C.py [--workers 6]"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PY = str(HERE.parents[0] / "env/chipdiff/bin/python")
MANIFEST = HERE.parents[0] / "chipdiffusion/datasets/graph/C_test/manifest.json"
OUT = HERE / "runs/handoff"


def jobs():
    idx2d = {m["index"]: m["design"] for m in json.loads(MANIFEST.read_text())}
    out = [dict(design=d, mode=mode, sample=None, out=OUT / "_reference" / mode / d)
           for d in sorted(idx2d.values()) for mode in ("random", "reference")]
    for ev in sorted((HERE / "runs").glob("eval_*")):
        if not (ev / "done.json").exists():
            continue
        model = ev.name[len("eval_"):]
        for s in sorted(ev.rglob("sample*.pkl")):
            d = idx2d[int(s.stem[len("sample"):])]
            for mode in ("lgdp", "gp"):
                out.append(dict(design=d, mode=mode, sample=str(s), out=OUT / model / mode / d))
    return out


def run(j):
    if (j["out"] / "result.json").exists():
        return json.loads((j["out"] / "result.json").read_text())
    cmd = [PY, str(HERE / "handoff_C.py"), "--design", j["design"], "--mode", j["mode"], "--out", str(j["out"])]
    if j["sample"]:
        cmd += ["--sample", j["sample"]]
    subprocess.run(cmd, capture_output=True, text=True)
    p = j["out"] / "result.json"
    return json.loads(p.read_text()) if p.exists() else dict(design=j["design"], mode=j["mode"], error="no result")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    js = jobs()
    with ThreadPoolExecutor(a.workers) as ex:
        rs = list(ex.map(run, js))
    bad = [r for r in rs if r.get("error") or r.get("returncode") or r.get("final_hpwl_um") is None]
    print(f"hand-off jobs {len(rs)}, problems {len(bad)}")
    for r in bad[:10]:
        print("PROBLEM", r)


if __name__ == "__main__":
    main()
