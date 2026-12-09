# G2PT Environment Plan

Recommended conda env name: `g2pt_env`
Python version: `3.10`
Environment path: `/path/to/conda/envs/g2pt_env`

Executed commands:
```bash
conda create -n g2pt_env python=3.10 -y
cd /path/to/eda_synthesis_baselines/g2pt
/path/to/conda/envs/g2pt_env/bin/pip install -r requirements.txt
```

Dependency status: `installed`
datasets status: `IterableDataset available`
Installation succeeded: `True`

Smoke test commands:
```bash
/path/to/conda/envs/g2pt_env/bin/python -c "import model; import datasets_utils; print('import_ok')"
/path/to/conda/envs/g2pt_env/bin/python sample.py --help
```

Smoke test result: `pass`

Unresolved dependency risks:
- Torch wheel installed is newer and emits a CUDA driver compatibility warning on this host.
- Official checkpoint-based generation was not run in Phase 1.1.

## Phase 2A CUDA Smoke Record

User-reported current CUDA smoke status before Phase 2A:
- torch: `2.11.0+cu128`
- torch.version.cuda: `12.8`
- torch.cuda.is_available(): `True`
- detected GPU: `NVIDIA A100-PCIE-40GB`

Phase 2A local probe in this command context:
```json
{
  "torch": "2.11.0+cu128",
  "torch_cuda": "12.8",
  "cuda_available": false,
  "gpu": null
}
```
Phase 2A does not require GPU execution; no training or generation was launched.
