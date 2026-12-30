"""Checkpoint loading and Gaussian-noise centroid evaluation."""

from __future__ import annotations

import numpy as np
import torch

from gan_seg.eval_cross_domain import centroid_metrics
from gan_seg.inference_centroid import seg_logits_from_model


def evaluate_centroids_noisy(
    model,
    ds,
    device,
    distance_threshold=6.0,
    noise_std=0.0,
    n_samples=100,
    seed=123,
):
    """Mean per-patch centroid precision, recall and F1 under additive Gaussian noise."""
    model.eval()
    pr_list: list[float] = []
    rc_list: list[float] = []
    f1_list: list[float] = []
    n = min(n_samples, len(ds))
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    for i in range(n):
        img, mask = ds[i]
        gt_mask = mask[0].numpy()

        with torch.no_grad():
            img_t = img.unsqueeze(0).to(device)
            if noise_std > 0:
                noisy_img_t = img_t + torch.randn_like(img_t, generator=rng) * noise_std
            else:
                noisy_img_t = img_t
            logits = seg_logits_from_model(model, noisy_img_t)
            pred_mask = (logits > 0.0).float()[0, 0].cpu().numpy()

        pr, rc, f1 = centroid_metrics(pred_mask, gt_mask, distance_threshold)
        pr_list.append(pr)
        rc_list.append(rc)
        f1_list.append(f1)

    return (
        float(np.mean(pr_list)),
        float(np.mean(rc_list)),
        float(np.mean(f1_list)),
    )


def load_benchmark_model(model_name, ckpt_path, device):
    from gan_seg.train_benchmark import get_model

    m = get_model(model_name, device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device)["G"])
    m.eval()
    return m
