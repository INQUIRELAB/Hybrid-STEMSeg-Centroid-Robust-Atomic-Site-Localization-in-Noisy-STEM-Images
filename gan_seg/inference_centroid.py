"""Forward-pass helper shared by the evaluation modules."""

from __future__ import annotations

import torch
import torch.nn as nn


def seg_logits_from_model(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return the segmentation logits for a batch of images."""
    return model(x)
