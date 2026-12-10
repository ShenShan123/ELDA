#!/usr/bin/env python3
"""Strict load check for the official ChipDiffusion Large+v2 checkpoint (no repository files modified).

The upstream Checkpointer falls back silently (common/checkpoint.py:41-50), so this builds the model from the
checkpoint's own config.yaml, loads with strict=True, compares the parameter count with the published 6,285,058,
and confirms the loaded weights differ from a fresh random initialization. Writes notes/checkpoint_check.json."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf

REPO = Path("/path/to/chipdiffusion_workspace/chipdiffusion")
ASSET = Path("/path/to/chipdiffusion_workspace/chipdiffusion_assets/pretrained/large-v2")
OUT = Path(__file__).resolve().parent / "notes/checkpoint_check.json"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "diffusion"))
import models  # noqa: E402  (diffusion/models.py)


def main():
    ckpt_path = ASSET / "large-v2.ckpt"
    cfg = OmegaConf.load(ASSET / "config.yaml")
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    params = {k: cfg.model[k] for k in cfg.model}  # nested values stay DictConfig, as eval.py passes them
    params.update(num_classes=cfg.num_classes, input_shape=(1, 2), device="cpu")
    report = dict(checkpoint=str(ckpt_path), sha256=sha, torch=torch.__version__, top_level_keys=sorted(ckpt.keys()),
                  config_family=cfg.family, published_params=6285058)
    guidance = OmegaConf.load(REPO / "diffusion/configs/guidance/opt.yaml").model  # eval default (config_eval.yaml)
    # The documented clustered evaluation (README.md:88) uses family continuous_diffusion with guidance@_here_=opt.
    for family, cls, extra in (("continuous_diffusion", models.ContinuousDiffusionModel, {}),
                               ("continuous_diffusion+opt_guidance", models.ContinuousDiffusionModel,
                                {k: guidance[k] for k in guidance})):
        torch.manual_seed(0)
        model = cls(**{**params, **extra})  # eval guidance settings override the training config
        fresh = {k: v.clone() for k, v in model.state_dict().items()}
        try:
            missing = model.load_state_dict(ckpt["model"], strict=True)
            ok, err = True, None
        except Exception as e:  # recorded, not swallowed
            ok, err = False, repr(e)[:2000]
        n = sum(p.numel() for p in model.parameters())
        changed = sum(not torch.equal(fresh[k], v) for k, v in model.state_dict().items() if v.is_floating_point())
        total = sum(v.is_floating_point() for v in model.state_dict().values())
        report[family] = dict(strict_load=ok, error=err, params=n, params_match=n == 6285058,
                              float_tensors_changed_from_random=f"{changed}/{total}")
        print(family, report[family], flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
