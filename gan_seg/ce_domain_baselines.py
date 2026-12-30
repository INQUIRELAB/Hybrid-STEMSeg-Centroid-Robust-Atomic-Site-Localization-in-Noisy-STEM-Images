"""Loaders for the AtomAI and AtomSegNet baseline checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def try_load_atomai(device):
    ckpt = ROOT / "gan_seg/checkpoints_runs/sm_bfo_centroid_atomai_unet_seed42/gan_seg_best.pt"
    if not ckpt.is_file():
        return None, f"missing {ckpt}"
    try:
        from gan_seg.train_atomai_xy_atms import build_atomai_net

        cfg_path = ckpt.parent / "config.json"
        if not cfg_path.is_file():
            return None, f"missing config beside {ckpt}"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model = build_atomai_net(cfg, device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["G"])
        model.eval()
        return model, str(ckpt)
    except Exception as e:
        return None, f"load_failed: {e}"


def try_load_atomsegnet(device):
    ckpt = ROOT / "gan_seg/checkpoints_runs/sm_bfo_centroid_atomsegnet_unet_seed42/gan_seg_best.pt"
    if not ckpt.is_file():
        return None, f"missing {ckpt}"
    try:
        from gan_seg.models_atomsegnet import AtomSegNetUNet

        model = AtomSegNetUNet(colordim=1).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["G"])
        model.eval()
        return model, str(ckpt)
    except Exception as e:
        return None, f"load_failed: {e}"
