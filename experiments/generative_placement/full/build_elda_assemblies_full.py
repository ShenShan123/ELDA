#!/usr/bin/env python3
"""Full study: build ELDA refills of the base designs with the frozen v7 io_pair splice (copy of pilot/build_elda_assemblies_v7.py).

Difference from the pilot builder: soft exclusion. Refill k excludes candidates used by earlier refills of the same design
only while at least MIN_POOL_PER_PARTITION x partitions candidates remain; otherwise it uses the full pool (reuse counted).

Each refill runs in a fresh Python process (--one) because v7 swaps functions in-process. Refill k of a design uses only
candidates not used by refills 0..k-1 of that design (primary selection and fillers), applied by wrapping the paper's
selection and the v2 filler rule inside that process. Frozen splice code is hash-checked and never modified.
Writes elda_assemblies/<design>/v<k>/{result.json, work/...}.
Usage: build_elda_assemblies_v7.py [--variants 4] [--workers 8]"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ABL = HERE.parents[1] / "scaffold_splice_ablation_20261112"
MIN_POOL_PER_PARTITION = 3
OUT = HERE / "elda_assemblies"
PY = "/path/to/conda/envs/autograph/bin/python"


def frozen():
    block = (ABL / "FROZEN_SPLICE_CHOICE.md").read_text().split("Amendment")[-1]
    return {m.group(2): m.group(1) for m in re.finditer(r"([0-9a-f]{64})\s+(\S+\.py)", block)}


def check_frozen():
    f = frozen(); assert len(f) == 6 and "splice_ablation_v7.py" in f, f
    for name, sha in f.items():
        assert hashlib.sha256((ABL / name).read_bytes()).hexdigest() == sha, f"frozen splice code changed: {name}"


def one(design, manifest, k):
    check_frozen()
    sys.path.insert(0, str(ABL))
    import splice_ablation as v1
    import splice_ablation_v2 as v2
    import splice_ablation_v7 as v7
    m = v1.modules()
    prepare = m["prepare"]
    used = set()
    for j in range(k):
        prev = json.loads((OUT / design / f"v{j}" / "result.json").read_text())
        if prev.get("status") != "ok":
            raise RuntimeError(f"refill v{j} not ok")
        used |= set(prev["candidates"])
    orig_select, orig_fill = prepare.select_for_design, v2.choose_fillers
    captured = {}
    import torch
    parts = len(torch.load(manifest, map_location="cpu", weights_only=False)["partition_records"])
    def allowed(profiles):
        pool = [p for p in profiles if str(p["path"]) not in used]
        captured["soft_exclusion_relaxed"] = len(pool) < MIN_POOL_PER_PARTITION * parts
        return profiles if captured["soft_exclusion_relaxed"] else pool
    def select(path, cache, arities):
        sub = dict(cache["v61"], profiles=allowed(cache["v61"]["profiles"]))
        return orig_select(path, {"v61": sub}, arities)
    def fill(profiles, primary, target_cells, used_now):
        out = orig_fill(allowed(profiles), primary, target_cells, used_now); captured["fillers"] = out
        return out
    prepare.select_for_design, v2.choose_fillers = select, fill
    root = OUT / design / f"v{k}"
    v7.OUT = root / "work"
    did, res = v7.run_design((dict(design_id=design, manifest=manifest), True))
    r = res["io_pair"]
    cands = sorted({p for ms in captured.get("fillers", {}).values() for p in ms})
    status = "ok" if "error" not in r and r.get("yosys_pass") else "failed"
    verilog = root / "work/_io_pair/role_bind" / design / "export/assembled.practical.v"
    result = dict(design=design, variant=k, status=status, candidates=cands, verilog=str(verilog), top="assembled_v61",
                  soft_exclusion_relaxed=captured.get("soft_exclusion_relaxed"), **r)
    (root / "result.json").write_text(json.dumps(result, indent=1))


def design_worker(args):
    design, manifest, variants = args
    rows = []
    for k in range(variants):
        root = OUT / design / f"v{k}"; root.mkdir(parents=True, exist_ok=True)
        done = root / "result.json"
        if not (done.exists() and json.loads(done.read_text()).get("status") == "ok"):
            p = subprocess.run([PY, "-I", str(Path(__file__).resolve()), "--one", design, manifest, str(k)],
                               capture_output=True, text=True)
            (root / "log.txt").write_text(p.stdout + p.stderr)
            if not done.exists():
                done.write_text(json.dumps(dict(design=design, variant=k, status="exception", error=p.stderr[-1500:])))
        r = json.loads(done.read_text()); rows.append(r)
        if r.get("status") != "ok":
            break  # later refills depend on this one's candidate set
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--one", nargs=3, metavar=("DESIGN", "MANIFEST", "K"))
    a = ap.parse_args()
    if a.one:
        one(a.one[0], a.one[1], int(a.one[2])); return
    check_frozen()
    base = json.loads((HERE / "selection_final.json").read_text())["groups"]["base"]
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(design_worker, [(d["design"], d["manifest"], a.variants) for d in base]) for r in rs]
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"assemblies ok {len(ok)}/{len(base) * a.variants}")
    for k in ("degree_TV", "net_incidence_degree_TV", "cell_ratio", "materializer_repair_ops", "primary_inputs",
              "primary_outputs", "paired", "observable_cell_share"):
        vals = [r[k] for r in ok if k in r]
        if vals:
            print(f"  median {k}: {statistics.median(vals):.3f}")
    for r in rows:
        if r["status"] != "ok":
            print("FAILED", r["design"], r["variant"], str(r.get("error", ""))[-300:])


if __name__ == "__main__":
    main()
