# G2PT Install Notes

Repository: `tufts-ml/G2PT`
Commit: `e8957613d82ca5fdb916f6d63f76110d9431f5e9`
Environment: `g2pt_env`
Python: `/path/to/conda/envs/g2pt_env/bin/python`

Phase 1.1 actions:
- Created independent conda environment `g2pt_env` with Python 3.10.
- Installed G2PT dependencies with `pip install -r requirements.txt` inside `g2pt_env`.
- Verified `datasets.IterableDataset` is available.
- Re-ran import and config/help smoke tests.

No baseline generation logic was modified. No Source-Net repair, strict/Yosys gate, controlled assembly, full generation, or training was run.

Smoke status:
- import_success: `True`
- config_parse_success: `True`
- log: `/path/to/eda_synthesis_baselines/results/g2pt/smoke_test.log`

Known note:
- Torch emits a CUDA driver compatibility warning on import in this machine. CPU-level import/help smoke still passes.
- Official generation demo requires a checkpoint and was not run in Phase 1.1.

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
