#!/usr/bin/env python3
"""[Study C copy: reads fullC/placements/test and fullC/graphs/test; otherwise identical to pilot/handoff.py]
ChipDiffusion -> DREAMPlace hand-off (not in the ChipDiffusion repository; written for this study).

Given a placement of the clustered graph (ChipDiffusion sample{i}.pkl: lower-left positions in um, same format as
output0.pickle), every standard cell is placed at the centre of its cluster (cluster_map), written into the design's
OpenROAD-placed DEF in place of OpenROAD's positions (IO pins unchanged), and DREAMPlace (clean upstream build, CPU) is run
with fixed settings in a given mode:
  lgdp   : legalization + detailed placement only (measures the initial placement itself)
  gp     : global placement from the given positions, then legalization + detailed placement
  random : DREAMPlace's own random-centre initialisation (initial positions ignored; reference)
Mode "reference" feeds OpenROAD's own cell positions (pipeline sanity check). Final HPWL, overflow and runtime are parsed
from the DREAMPlace log. Same settings for every arm.
Usage: handoff.py --design D --mode lgdp|gp|random|reference [--sample sample.pkl] --out DIR"""
import argparse
import json
from pathlib import Path
import pickle
import re
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DP = HERE.parents[0] / "third_party/dreamplace_install"
PY = str(HERE.parents[0] / "env/chipdiff/bin/python")
PLATFORM = Path("/opt/OpenROAD-flow-scripts/flow/platforms/nangate45/lef")
SETTINGS = dict(gpu=0, num_threads=4, target_density=0.7, density_weight=8e-5, gamma=4.0, random_seed=1000,
                scale_factor=1.0, ignore_net_degree=100, enable_fillers=1, gp_noise_ratio=0.025, stop_overflow=0.07,
                dtype="float32", plot_flag=0, sort_nets_by_degree=0, deterministic_flag=1, routability_opt_flag=0,
                detailed_place_engine="", detailed_place_command="", legalize_flag=1, detailed_place_flag=1)


def cell_positions(design, mode, sample_path):
    dump = (HERE / "placements/test" / design / "placement_dump.txt").read_text().splitlines()
    cells = [l.split() for l in dump if l.startswith("I ")]
    if mode in ("reference", "random"):
        return {c[1]: (float(c[3]), float(c[4])) for c in cells}
    g = pickle.load(open(HERE / "graphs/test" / design / "graph0.pickle", "rb"))
    sample = np.asarray(pickle.load(open(sample_path, "rb")), dtype=float)
    centres = sample + g.x.numpy() / 2.0  # cluster centres (um)
    cmap = g.cluster_map.numpy()
    out = {}
    for i, c in enumerate(cells):  # converter order: cells first, then ports
        cx, cy = centres[cmap[i]]
        out[c[1]] = (cx - float(c[5]) / 2.0, cy - float(c[6]) / 2.0)
    return out


def write_def(design, positions, out_def):
    text = (HERE / "placements/test" / design / "placed.def").read_text()
    dbu = int(re.search(r"UNITS DISTANCE MICRONS (\d+)", text).group(1))
    core = re.search(r"DIEAREA \( (-?\d+) (-?\d+) \) \( (-?\d+) (-?\d+) \)", text)
    x0, y0, x1, y1 = map(int, core.groups())
    head, rest = text.split("\nCOMPONENTS", 1)
    comps, tail = rest.split("END COMPONENTS", 1)
    def repl(m):
        name = m.group(1).replace("\\", "")
        if name not in positions and m.group(1) not in positions:
            return m.group(0)
        x, y = positions.get(m.group(1), positions.get(name))
        X = int(min(max(round(x * dbu), x0), x1)); Y = int(min(max(round(y * dbu), y0), y1))
        return f"- {m.group(1)} {m.group(2)} + PLACED ( {X} {Y} ) N ;"
    comps = re.sub(r"- (\S+) (\S+)\s*\+ (?:PLACED|FIXED) \( -?\d+ -?\d+ \) \S+ ;", repl, comps)
    Path(out_def).write_text(head + "\nCOMPONENTS" + comps + "END COMPONENTS" + tail)


def run(design, mode, sample, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    pos = cell_positions(design, mode, sample)
    write_def(design, pos, out / f"{design}.init.def")
    cfg = dict(SETTINGS, lef_input=[str(PLATFORM / "NangateOpenCellLibrary.tech.lef"), str(PLATFORM / "NangateOpenCellLibrary.macro.mod.lef")],
               def_input=str(out / f"{design}.init.def"), result_dir=str(out / "result"),
               global_place_flag=0 if mode in ("lgdp", "reference") else 1,
               random_center_init_flag=1 if mode == "random" else 0,
               global_place_stages=[dict(num_bins_x=64, num_bins_y=64, iteration=1000, learning_rate=0.01,
                                         wirelength="weighted_average", optimizer="nesterov",
                                         Llambda_density_weight_iteration=1, Lsub_iteration=1)])
    (out / "dreamplace.json").write_text(json.dumps(cfg, indent=1))
    t0 = time.time()
    p = subprocess.run([PY, "dreamplace/Placer.py", str(out / "dreamplace.json")], cwd=DP, capture_output=True, text=True,
                       env={"OMP_NUM_THREADS": "4", "PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": ""}, timeout=3600)
    log = p.stdout + p.stderr
    (out / "dreamplace.log").write_text(log)
    # final legal HPWL = last value reported by detailed placement ("hpwl A => B"), in DEF units; converted to um
    dbu = int(re.search(r"UNITS DISTANCE MICRONS (\d+)", (out / f"{design}.init.def").read_text()).group(1))
    hp = re.findall(r"hpwl\s+[0-9.]+\s+=>\s+([0-9.]+)", log)
    ovf = re.findall(r"Overflow\s*=?\s*([0-9.eE+-]+)", log)
    res = dict(design=design, mode=mode, returncode=p.returncode, seconds=time.time() - t0,
               final_hpwl_um=float(hp[-1]) / dbu if hp else None, last_gp_overflow=float(ovf[-1]) if ovf else None)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", required=True); ap.add_argument("--mode", required=True)
    ap.add_argument("--sample"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(json.dumps(run(a.design, a.mode, a.sample, a.out)))
