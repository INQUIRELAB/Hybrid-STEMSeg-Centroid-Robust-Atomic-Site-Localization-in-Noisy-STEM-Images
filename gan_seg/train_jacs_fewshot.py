"""Helpers for few-shot fine-tuning from pretrained checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def set_batchnorm_eval(model: nn.Module) -> None:
    """Use pretrained BN stats (no batch-variance) — required for batch_size=1 on DeepLabV3+."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()


def load_pretrained(model: torch.nn.Module, ckpt_path: Path, device: torch.device, strict: bool = False) -> None:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    inc = model.load_state_dict(ckpt["G"], strict=strict)
    if inc.missing_keys or inc.unexpected_keys:
        print("load_state_dict:", inc)
