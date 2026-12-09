# autograph_native Install Notes

Repository: `BorgwardtLab/AutoGraph`
Remote: `https://github.com/BorgwardtLab/AutoGraph.git`
Commit: `3dd81701f533781e390919f0858a57dd5e4089ab`

Phase 1 did not install dependencies into the main Source-Net environment.
Recommended installation is isolated per-baseline conda environment.

Dependency files found:
- `README.md`
- `configs/test.yaml`
- `configs/train.yaml`
- `environment.yaml`
- `pyproject.toml`

Smoke result:
- import_success: `True`
- config_parse_success: `True`
- log: `/path/to/eda_synthesis_baselines/results/autograph_native/smoke_test.log`
