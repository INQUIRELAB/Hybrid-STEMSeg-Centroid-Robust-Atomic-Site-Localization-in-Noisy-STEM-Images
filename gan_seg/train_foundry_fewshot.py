"""Evaluation helper for Foundry few-shot fine-tuning."""

from __future__ import annotations

import torch

from gan_seg.dataset_patches import build_atom_mask_from_com
from gan_seg.eval_cross_domain import centroid_metrics, iou_np
from gan_seg.foundry_data import load_sample, prepare_image_coords
from gan_seg.jacs_data import normalize_patch2d


@torch.no_grad()
def evaluate_records(
    model: torch.nn.Module,
    records: list[dict],
    device: torch.device,
    mask_sigma: float,
    centroid_match_px: float,
) -> list[dict]:
    model.eval()
    rows = []
    for rec in records:
        img, coords_yx = load_sample(rec["file"])
        try:
            img_c, coords_c = prepare_image_coords(img, coords_yx)
        except ValueError:
            continue
        if len(coords_c) < 1:
            continue
        h, w = img_c.shape
        mask = build_atom_mask_from_com(h, w, coords_c, 0, 0, sigma=mask_sigma)
        x = torch.from_numpy(normalize_patch2d(img_c)).to(device)
        logits = model(x.unsqueeze(0))
        pred = (logits > 0.0).float()[0, 0].cpu().numpy()
        pr, rc, f1 = centroid_metrics(pred, mask, centroid_match_px)
        iou = iou_np(pred, mask)
        rows.append(
            {
                "category": rec["category"],
                "image_id": rec["id"],
                "f1": f1,
                "iou": iou,
                "precision": pr,
                "recall": rc,
                "mean_pred_fg": float(pred.mean()),
                "logit_max": float(logits.max().item()),
            }
        )
    return rows
