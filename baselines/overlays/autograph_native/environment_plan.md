# autograph_native Environment Plan

Recommended conda env name: `autograph_native_env`
Recommended Python version: `>=3.9`

Installation commands:
```bash
conda env create -f environment.yaml
conda activate autograph
pip install -e .
```
PyTorch/CUDA: specified by `environment.yaml` if present.

Unresolved dependency risks:
- Phase 1 did not install dependencies.
- Smoke failures are treated as dependency/setup blockers, not model failures.
- Official demos may require datasets or checkpoints and are not run in Phase 1.

Installation succeeded: `False`
Smoke test command: `/path/to/conda/envs/autograph/bin/python -c import autograph; print('import_ok'); /path/to/conda/envs/autograph/bin/python train.py --help`
Smoke test result: `pass`
