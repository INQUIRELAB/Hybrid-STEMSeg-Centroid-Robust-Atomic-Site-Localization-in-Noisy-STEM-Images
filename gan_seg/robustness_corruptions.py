"""Corruption operators for robustness evaluation."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter


def apply_corruption(
    img_t: torch.Tensor,
    corruption: str,
    severity: float,
    torch_rng: torch.Generator,
    np_rng: np.random.Generator,
) -> torch.Tensor:
    if corruption == "clean":
        return img_t
    if corruption == "gaussian":
        return img_t + torch.randn_like(img_t, generator=torch_rng) * float(severity)
    if corruption == "blur":
        arr = img_t[0, 0].detach().cpu().numpy()
        out = gaussian_filter(arr, sigma=float(severity))
        return torch.from_numpy(out).to(img_t.device, dtype=img_t.dtype).unsqueeze(0).unsqueeze(0)
    if corruption == "contrast":
        mu = img_t.mean(dim=(-1, -2), keepdim=True)
        return (img_t - mu) * float(severity) + mu
    if corruption == "poisson":
        arr = img_t[0, 0].detach().cpu().numpy()
        amin, amax = arr.min(), arr.max()
        if amax - amin < 1e-8:
            return img_t
        norm = (arr - amin) / (amax - amin)
        peak = float(severity)
        noisy = np_rng.poisson(np.clip(norm, 0.0, 1.0) * peak) / peak
        out = noisy * (amax - amin) + amin
        return torch.from_numpy(out).to(img_t.device, dtype=img_t.dtype).unsqueeze(0).unsqueeze(0)
    if corruption == "mixed":
        z = apply_corruption(img_t, "gaussian", 0.8 * float(severity), torch_rng, np_rng)
        z = apply_corruption(z, "blur", 1.0 * float(severity), torch_rng, np_rng)
        z = apply_corruption(z, "contrast", max(0.2, 1.0 - 0.35 * float(severity)), torch_rng, np_rng)
        z = apply_corruption(z, "poisson", max(2.0, 10.0 / max(float(severity), 0.2)), torch_rng, np_rng)
        return z
    raise ValueError(f"Unsupported corruption: {corruption}")


