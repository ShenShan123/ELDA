# ChipDiffusion baseline reproduction (2026-11-12)

## Setup

* **Code:** local clone of `/path/to/chipdiffusion_workspace/chipdiffusion` at 6973e90, in `chipdiffusion/` (the shared
  checkout is untouched).
* **Environment:** `env/chipdiff`, cloned offline from `dsbrouter` (left unchanged).
  * torch 2.4.1+cu121 (repo pins 2.2.1), torch-geometric 2.4.0, numpy 1.26.4 (repo 1.23.5), wandb 0.13.10,
    setuptools 69.5.1.
  * Full list: `env/pip_freeze.txt`.
* **Assets:** `/path/to/chipdiffusion_workspace/chipdiffusion_assets`, downloaded by Codex; all 74 files match
  `SHA256SUMS`.
* **Checkpoint:** `large-v2.ckpt`, sha256 6e6c268e115877c7... (`notes/checkpoint_check.json`).
  * strict `load_state_dict`: passed.
  * Parameters: 6,285,058, equal to the published figure.
  * 207 of 219 float tensors differ from a fresh random initialization.
  * The eval log also shows `successfully loaded state dict for model`.
* **hMETIS 1.5:** official binaries copied to `third_party/hmetis`. `shmetis` and `hmetis` partition the bundled
  `s13207P.hgr` (8,772 vertices) into 4 balanced parts.
* **DREAMPlace:** clean upstream `/path/to/chipdiffusion_workspace/DREAMPlace` @ 4adf954, built out of source.
  * Install: `third_party/dreamplace_install`.
  * Build settings: Boost 1.82 in `third_party/boost`, CUDA 12.8 nvcc, arch 8.0, CXX11 ABI 0.
  * Source tree unchanged (`git status` clean).
  * `hpwl_unittest` gives 9.5 on CPU, CUDA and atomic variants; `electric_potential_unittest` runs.

## Run

1. **Clustering:** `parsing/cluster.py benchmark_dir=benchmarks/ibm use_placed_def=False`, on ibm01 only.
   * 38 s on CPU.
   * Result: 758 nodes (512 clusters + 246 macros), 41,370 edges.
   * Note: Python 3.10 `rglob` does not follow symlinked directories, so the benchmark was copied, not linked.
2. **Evaluation:** `diffusion/eval.py method=eval_guided task=ibm.cluster512.v1`, with the absolute
   `from_checkpoint`, `num_output_samples=1`, `seed=300`, `logger.wandb=False`, on GPU 4 (shared).
   * Log: `logs/repro_ibm01_eval.log`.

| ibm01 | This run | Repo reference (`placements/clustered-ibm/metrics.csv`, row 0) |
|---|---|---|
| hpwl_ratio | 1.034 | 0.973 (0.96-1.04 over 18 designs) |
| legality_2 | 1.000 | 0.99994 |
| original_hpwl_normalized | 2157.5 | 2101.7 |
| model_time (s) | 229 | 86 |
| nodes / edges | 758 / 41,370 | 758 / 42,290 |

## Differences from the reference

* **Clustering:** hMETIS is randomized, so our partition differs. The reference HPWL itself differs between the
  two clusterings (2157 vs 2102).
* **Samples:** one sample and one seed.
* **Checkpoint:** the reference config names `v2_gmix1.6_2x...step_250000`, not the released `large-v2`
  (`v2.61.finetune_large`), so the published metrics may not come from this checkpoint.
* **Runtime:** inflated because GPU 4 was shared with routing evaluations.

## Gaps found

* No DREAMPlace integration exists in the repo: there is no hand-off from cluster positions to DREAMPlace.
* The DEF/LEF parsers are fragile (see the audit).
* OpenROAD placed DEFs from the routing study were not kept, so placement labels must be regenerated.
