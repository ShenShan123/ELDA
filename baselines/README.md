# Generic Graph-Generation Baselines for ELDA

This directory packages the exact local patches, dataset adapters, custom
tokenizers, evaluation bridges, and training/sampling scripts used to compare
ELDA against generic graph generators on the Nangate45 gate-level subcircuit
benchmark.

## Upstream Repositories and Pinned Commits

| Baseline | Upstream Repository | Base Commit | Pretrained Checkpoint (`yuey1801/ELDA-Checkpoints`) |
|---|---|---|---|
| AutoGraph-labeled | `https://github.com/BorgwardtLab/AutoGraph.git` | `3dd81701f533781e390919f0858a57dd5e4089ab` | `baselines/autograph_native/best.pt` |
| G2PT-labeled | `https://github.com/tufts-ml/G2PT.git` | `e8957613d82ca5fdb916f6d63f76110d9431f5e9` | `baselines/g2pt/ckpt_best.pt` |
| DiGress-full | `https://github.com/cvignac/DiGress.git` | `780242b8d3e7d78316bb5cf90c639fb0cd4c6079` | `baselines/digress/epoch=12.ckpt`, `baselines/digress/last-v1.ckpt` |
| GraphGPT (masked eval) | `https://github.com/alibaba/graph-gpt.git` | `69e007169b7a177d32bb43f7a2af68567fc58539` | `baselines/graphgpt/epoch_2_model.pt` |

Frozen 1,024-sample baseline outputs and final comparison tables are archived in
`yuey1801/ELDA-Artifacts` under `baselines/`.

## Layout

- `patches/`: Exact `git diff` patches against each pinned upstream commit.
- `overlays/`: Custom `gc_full` dataset adapters, configs, and G2PT tokenizers.
- `eval_bridge/`: Input-format adapters, decoders, and common-view evaluators.
- `scripts/`: Training, sampling, deterministic realization/repair, and table drivers.
- `configs/` & `tests/`: Compact baseline configs and repair-accounting unit tests.
- `BASELINE_REPRODUCIBILITY_AUDIT.md`: Frozen hyperparameter, split, and checkpoint SHA-256 audit.

## Reconstructing the Patched Baseline Workspace

```bash
bash baselines/apply_patches.sh /path/to/baselines_workspace
```

Each baseline uses its own upstream Conda environment (see
`overlays/<method>/environment_plan.md` and `overlays/g2pt/g2pt_env_pip_freeze.txt`).
Hardcoded host paths in historical scripts have been replaced with `/path/to/...`
placeholders; pass the corresponding CLI arguments or adjust paths to your local
dataset and workspace root before launching training or sampling.
