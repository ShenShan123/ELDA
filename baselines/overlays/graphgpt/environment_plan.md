# graphgpt Environment Plan

Recommended conda env name: `graphgpt_env`
Recommended Python version: `3.10`

Installation commands:
```bash
conda create -n graphgpt_env python=3.10 "numpy<2"
conda activate graphgpt_env
pip install -r requirements.txt
# install torch/pyg wheels matching local CUDA separately
```
PyTorch/CUDA: README recommends PyTorch 2.5.1 and CUDA 12.4 for current versions.

Unresolved dependency risks:
- Phase 1 did not install dependencies.
- Smoke failures are treated as dependency/setup blockers, not model failures.
- Official demos may require datasets or checkpoints and are not run in Phase 1.

Installation succeeded: `False`
Smoke test command: `/path/to/conda/envs/autograph/bin/python -c import src; print('import_ok'); /path/to/conda/envs/autograph/bin/python tests/test_forward_minimal.py`
Smoke test result: `pass`
