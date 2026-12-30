"""Follow-up analyses on the HPO-selected checkpoints.

Output: results_communications_engineering/hpo_optimized/reviewer_followup/

Phases:
  audits        Foreground-fraction audit and nominal physical scale
  all_trials    Gaussian evaluation of every HPO search and optimizer-ablation trial
  matching      Greedy, sorted-greedy, Hungarian and Sinkhorn matching
  downstream    Corruption suite and centroid threshold/tolerance sensitivity
                (structural errors: gan_seg.ce_recalc_structural_errors)
  ptfe          Pt/Fe held-out few-shot adaptation
  foundry       Foundry few-shot adaptation
  pos_weight    Gaussian evaluation of the pos_weight ablation
  summary       Write SUMMARY.md
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr
from skimage.measure import label, regionprops

from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_cross_domain import centroid_metrics, iou_np
from gan_seg.eval_noise_SOTA import evaluate_centroids_noisy, load_benchmark_model
from gan_seg.geometry_metrics import (
    greedy_match_distances,
    nn_spacing_errors_matched,
)
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.robustness_corruptions import apply_corruption

ROOT = Path(__file__).resolve().parents[1]
HPO_ROOT = ROOT / "results_communications_engineering" / "hpo_optimized"
OUT = HPO_ROOT / "reviewer_followup"
WIN_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_optimized"
SEARCH_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_search"
ABL_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_ablation"
PW_ROOT = ROOT / "gan_seg" / "checkpoints_pos_weight_ablation"
COM_PROC = ROOT / "data" / "processed" / "sm_bfo_com"
ATM_PROC = ROOT / "data" / "processed" / "sm_bfo_centroid"
SMBFO_NPY = ROOT / "data" / "SmBFO_composition_series.npy"

MODELS = [
    ("Hybrid-STEMSeg", "hybrid-nogan"),
    ("Hybrid-NoTransformer", "hybrid-notransformer"),
    ("UNet", "unet"),
    ("DeepLabV3+", "deeplabv3plus"),
    ("SegFormer", "segformer"),
]
SLUG_TO_DISPLAY = {s: d for d, s in MODELS}
GAUSS_LEVELS = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0]
BFO_A_PC_ANGSTROM = 3.96  # nominal pseudocubic BiFeO3 lattice constant (A)


def log(msg: str) -> None:
    print(f"[followup {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _best_val_from_log(log_path: Path) -> tuple[float | None, int]:
    if not log_path.is_file():
        return None, 0
    best = None
    n_epochs = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        n_epochs += 1
        v = float(rec["val_loss"])
        best = v if best is None else min(best, v)
    return best, n_epochs


def phase_audits() -> None:
    out_dir = OUT / "audits"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Exact foreground pixel balance across train/val shards
    log("Auditing foreground pixel fraction and neg/pos ratios")
    bal_rows = []
    for name, proc in (("sm_bfo_com", COM_PROC), ("sm_bfo_centroid", ATM_PROC)):
        if not proc.is_dir():
            continue
        for split in ("train", "val"):
            shards = sorted(glob.glob(str(proc / split / "*.npz")))
            if not shards:
                shards = sorted(glob.glob(str(proc / f"*{split}*.npz")))
            if not shards:
                continue
            total_px = 0
            sum_cont = 0.0
            sum_bin05 = 0
            sum_bin01 = 0
            n_patches = 0
            for sp in shards:
                d = np.load(sp)
                mk = next((k for k in d.keys() if "mask" in k.lower() or k == "y"), None)
                if mk is None:
                    continue
                y = d[mk].astype(np.float64)
                n_patches += y.shape[0]
                total_px += y.size
                sum_cont += float(y.sum())
                sum_bin05 += int((y > 0.5).sum())
                sum_bin01 += int((y > 0.1).sum())
            if total_px == 0:
                continue
            fc = sum_cont / total_px
            fb05 = sum_bin05 / total_px
            fb01 = sum_bin01 / total_px
            bal_rows.append(
                {
                    "dataset": name,
                    "split": split,
                    "n_patches": n_patches,
                    "total_pixels": total_px,
                    "mean_continuous_mask": fc,
                    "neg_over_pos_continuous": (1.0 - fc) / max(fc, 1e-12),
                    "frac_gt_0p5": fb05,
                    "neg_over_pos_gt_0p5": (1.0 - fb05) / max(fb05, 1e-12),
                    "frac_gt_0p1": fb01,
                    "neg_over_pos_gt_0p1": (1.0 - fb01) / max(fb01, 1e-12),
                }
            )
            log(
                f"  {name}/{split}: n={n_patches} mean_cont={fc:.4f} (neg/pos={(1-fc)/fc:.2f}) "
                f"frac>0.5={fb05:.4f} (neg/pos={(1-fb05)/fb05:.2f})"
            )
    write_csv(out_dir / "class_balance_audit.csv", bal_rows)

    # 2) Physical calibration metadata & nominal lattice spacing audit
    log("Auditing SmBFO_composition_series.npy for scale metadata & d_NN")
    cal_rows = []
    meta_keys_union: set[str] = set()
    scalar_or_str_meta: list[str] = []
    val_keys = []
    if (COM_PROC / "manifest.json").is_file():
        man = json.loads((COM_PROC / "manifest.json").read_text(encoding="utf-8"))
        val_keys = list(man.get("val_keys", []))

    if SMBFO_NPY.is_file():
        data = np.load(SMBFO_NPY, allow_pickle=True).item()
        for k, v in sorted(data.items()):
            if not isinstance(v, dict):
                continue
            meta_keys_union.update(v.keys())
            for kk, vv in v.items():
                if not hasattr(vv, "shape") or (hasattr(vv, "ndim") and vv.ndim == 0):
                    scalar_or_str_meta.append(f"{k}.{kk}={vv!r}")
            img_shape = v["main_image"].shape if "main_image" in v else (0, 0)
            nn_med_com = float("nan")
            nn_iqr_com = float("nan")
            if "xy_COM" in v:
                pts = np.asarray(v["xy_COM"], dtype=np.float64)[:, :2]
                pts = pts[np.all(np.isfinite(pts), axis=1)]
                if len(pts) > 10:
                    # Use cKDTree for speed on ~24k points
                    from scipy.spatial import cKDTree

                    tree = cKDTree(pts)
                    dists, _ = tree.query(pts, k=2)
                    nn = dists[:, 1]
                    nn_med_com = float(np.median(nn))
                    nn_iqr_com = float(np.percentile(nn, 75) - np.percentile(nn, 25))
            a_norm_med = float("nan")
            b_norm_med = float("nan")
            if "a" in v:
                a_arr = np.asarray(v["a"], dtype=np.float64)
                a_arr = a_arr[np.all(np.isfinite(a_arr), axis=1)]
                if len(a_arr):
                    a_norm_med = float(np.median(np.linalg.norm(a_arr, axis=1)))
            if "b" in v:
                b_arr = np.asarray(v["b"], dtype=np.float64)
                b_arr = b_arr[np.all(np.isfinite(b_arr), axis=1)]
                if len(b_arr):
                    b_norm_med = float(np.median(np.linalg.norm(b_arr, axis=1)))

            scale_nom = BFO_A_PC_ANGSTROM / nn_med_com if np.isfinite(nn_med_com) and nn_med_com > 0 else float("nan")
            cal_rows.append(
                {
                    "frame_key": k,
                    "is_val": k in val_keys,
                    "height_px": img_shape[0],
                    "width_px": img_shape[1],
                    "n_xy_COM": len(v["xy_COM"]) if "xy_COM" in v else 0,
                    "d_nn_median_px": nn_med_com,
                    "d_nn_iqr_px": nn_iqr_com,
                    "a_vec_norm_median": a_norm_med,
                    "b_vec_norm_median": b_norm_med,
                    "nominal_angstrom_per_px_if_3p96A": scale_nom,
                    "nominal_pm_per_px_if_3p96A": scale_nom * 100.0 if np.isfinite(scale_nom) else float("nan"),
                    "match_6px_in_d_nn": 6.0 / nn_med_com if np.isfinite(nn_med_com) and nn_med_com > 0 else float("nan"),
                }
            )
    write_csv(out_dir / "physical_calibration.csv", cal_rows)

    all_dnn = [r["d_nn_median_px"] for r in cal_rows if np.isfinite(r["d_nn_median_px"])]
    val_dnn = [r["d_nn_median_px"] for r in cal_rows if r["is_val"] and np.isfinite(r["d_nn_median_px"])]
    med_all = float(np.median(all_dnn)) if all_dnn else float("nan")
    med_val = float(np.median(val_dnn)) if val_dnn else float("nan")
    scale_val = BFO_A_PC_ANGSTROM / med_val if np.isfinite(med_val) and med_val > 0 else float("nan")
    scale_all = BFO_A_PC_ANGSTROM / med_all if np.isfinite(med_all) and med_all > 0 else float("nan")

    cal_summary = {
        "has_embedded_pixel_size_metadata": False,
        "all_dict_keys": sorted(meta_keys_union),
        "scalar_or_str_entries": scalar_or_str_meta[:50],
        "nominal_reference_a_pc_angstrom": BFO_A_PC_ANGSTROM,
        "median_d_nn_all_frames_px": med_all,
        "median_d_nn_val_frames_px": med_val,
        "nominal_angstrom_per_px_all": scale_all,
        "nominal_angstrom_per_px_val": scale_val,
        "nominal_pm_per_px_val": scale_val * 100.0 if np.isfinite(scale_val) else float("nan"),
        "match_6px_fraction_of_d_nn_val": 6.0 / med_val if np.isfinite(med_val) and med_val > 0 else float("nan"),
        "note": (
            "No calibrated pixel-size or field-of-view metadata is stored in "
            "SmBFO_composition_series.npy. Reported Angstrom/pm values are nominal "
            "estimates anchored to pseudocubic BiFeO3 a_pc = 3.96 A (note: Sm doping "
            "0-20% slightly shifts lattice spacing; verify exact sublattice identity "
            "of xy_COM before asserting exact pm calibration). Dimensionless d_NN "
            "fractions and raw pixels are exact."
        ),
    }
    (out_dir / "physical_calibration_summary.json").write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")
    log(
        f"  d_NN median: all={med_all:.2f} px, val={med_val:.2f} px -> "
        f"nominal {scale_val:.4f} A/px ({scale_val*100:.2f} pm/px), 6 px = {6.0/med_val:.3f} d_NN"
    )


def _load_nominal_scale() -> tuple[float, float]:
    """Return (median_d_nn_val_px, nominal_angstrom_per_px_val)."""
    p = OUT / "audits" / "physical_calibration_summary.json"
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        return float(d["median_d_nn_val_frames_px"]), float(d["nominal_angstrom_per_px_val"])
    return float("nan"), float("nan")


def phase_all_trials(seed: int = 123) -> None:
    out_dir = OUT / "all_trials_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardedPatchDataset(str(COM_PROC), split="val")

    trial_dirs: list[tuple[str, Path]] = []
    if SEARCH_ROOT.is_dir():
        for d in sorted(SEARCH_ROOT.iterdir()):
            if d.is_dir() and (d / "gan_seg_best.pt").is_file():
                trial_dirs.append(("hpo_search", d))
    if ABL_ROOT.is_dir():
        for d in sorted(ABL_ROOT.iterdir()):
            if d.is_dir() and (d / "gan_seg_best.pt").is_file():
                trial_dirs.append(("opt_ablation", d))

    rows = []
    for source, tdir in trial_dirs:
        slug = tdir.name.split("__")[0]
        if slug not in SLUG_TO_DISPLAY:
            continue
        cfg_p = tdir / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
        tr = cfg.get("training", {})
        best_val, n_ep = _best_val_from_log(tdir / "train_log.jsonl")
        ckpt = tdir / "gan_seg_best.pt"
        log(f"all_trials: {source}/{tdir.name} (best_val={best_val})")
        model = load_benchmark_model(slug, str(ckpt), device)
        for sig in GAUSS_LEVELS:
            pr, rc, f1 = evaluate_centroids_noisy(model, ds, device, 6.0, sig, n_samples=300, seed=seed)
            rows.append(
                {
                    "source": source,
                    "trial": tdir.name,
                    "model": SLUG_TO_DISPLAY[slug],
                    "slug": slug,
                    "lr": tr.get("lr"),
                    "optimizer": tr.get("optimizer", "adam"),
                    "weight_decay": tr.get("weight_decay", 1e-4),
                    "best_val_loss": best_val,
                    "epochs_ran": n_ep,
                    "noise_std": sig,
                    "centroid_f1": f1,
                    "precision": pr,
                    "recall": rc,
                }
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(out_dir / "all_trials_gaussian_full300.csv", rows)

    # Also emit a wide pivot table for easy inspection
    pivot_map: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (r["source"], r["trial"])
        if key not in pivot_map:
            pivot_map[key] = {
                "source": r["source"],
                "trial": r["trial"],
                "model": r["model"],
                "lr": r["lr"],
                "optimizer": r["optimizer"],
                "best_val_loss": r["best_val_loss"],
                "epochs_ran": r["epochs_ran"],
            }
        pivot_map[key][f"f1_sig{r['noise_std']:.1f}"] = r["centroid_f1"]
    write_csv(out_dir / "all_trials_gaussian_pivot.csv", list(pivot_map.values()))
    log(f"Wrote {out_dir / 'all_trials_gaussian_full300.csv'} ({len(rows)} rows)")


def _centroids_from_bin(mask_np: np.ndarray) -> np.ndarray:
    lbl = label(mask_np > 0.5)
    props = regionprops(lbl)
    if not props:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray([p.centroid for p in props], dtype=np.float64)


def _match_greedy_order(dists: np.ndarray, tau: float) -> list[tuple[int, int, float]]:
    """Current repo greedy policy: iterate predictions in raster/label order."""
    n_p, n_g = dists.shape
    if n_p == 0 or n_g == 0:
        return []
    matched_g: set[int] = set()
    pairs = []
    for p in range(n_p):
        g = int(np.argmin(dists[p]))
        d = float(dists[p, g])
        if d <= tau and g not in matched_g:
            matched_g.add(g)
            pairs.append((p, g, d))
    return pairs


def _match_greedy_sorted(dists: np.ndarray, tau: float) -> list[tuple[int, int, float]]:
    """Globally distance-sorted greedy one-to-one matching."""
    n_p, n_g = dists.shape
    if n_p == 0 or n_g == 0:
        return []
    ps, gs = np.where(dists <= tau)
    if len(ps) == 0:
        return []
    ds = dists[ps, gs]
    order = np.argsort(ds, kind="mergesort")
    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs = []
    for idx in order:
        p, g, d = int(ps[idx]), int(gs[idx]), float(ds[idx])
        if p not in used_p and g not in used_g:
            used_p.add(p)
            used_g.add(g)
            pairs.append((p, g, d))
    return pairs


def _match_hungarian_partial_ot(dists: np.ndarray, tau: float) -> list[tuple[int, int, float]]:
    """Exact minimum-cost bipartite matching with unmatched cost tau (exact partial OT)."""
    n_p, n_g = dists.shape
    if n_p == 0 or n_g == 0:
        return []
    # Cap costs strictly above tau so Hungarian maximizes matched pairs while minimizing sum(d)
    # Using cost = d for d <= tau, and 2*tau + 1e3 otherwise ensures unmatched pairs are rejected,
    # while augmenting with dummy columns/rows of cost tau allows leaving points unmatched cleanly.
    big = tau + 1e4
    cost = np.full((n_p + n_g, n_p + n_g), tau, dtype=np.float64)
    sub = np.where(dists <= tau, dists, big)
    cost[:n_p, :n_g] = sub
    # Dummy-to-dummy cost 0
    cost[n_p:, n_g:] = 0.0
    r_ind, c_ind = linear_sum_assignment(cost)
    pairs = []
    for r, c in zip(r_ind, c_ind):
        if r < n_p and c < n_g and dists[r, c] <= tau:
            pairs.append((int(r), int(c), float(dists[r, c])))
    return pairs


def _sinkhorn_unbalanced_cost(dists: np.ndarray, reg: float = 0.5, reg_m: float = 10.0, n_iter: int = 80) -> float:
    """Log-stabilized unbalanced Sinkhorn OT transport cost (pure numpy, no POT needed)."""
    n_p, n_g = dists.shape
    if n_p == 0 and n_g == 0:
        return 0.0
    if n_p == 0 or n_g == 0:
        return float("nan")
    a = np.full(n_p, 1.0 / max(n_p, n_g), dtype=np.float64)
    b = np.full(n_g, 1.0 / max(n_p, n_g), dtype=np.float64)
    fi = reg_m / (reg_m + reg)
    f = np.zeros(n_p, dtype=np.float64)
    g = np.zeros(n_g, dtype=np.float64)
    M = dists
    log_a = np.log(a)
    log_b = np.log(b)
    for _ in range(n_iter):
        # Update f
        tmp_f = (-M + g[None, :]) / reg
        m_f = np.max(tmp_f, axis=1, keepdims=True)
        lse_f = m_f[:, 0] + np.log(np.sum(np.exp(tmp_f - m_f), axis=1) + 1e-300)
        f = fi * (reg * log_a - reg * lse_f)
        # Update g
        tmp_g = (-M + f[:, None]) / reg
        m_g = np.max(tmp_g, axis=0, keepdims=True)
        lse_g = m_g[0, :] + np.log(np.sum(np.exp(tmp_g - m_g), axis=0) + 1e-300)
        g = fi * (reg * log_b - reg * lse_g)
    log_P = (-M + f[:, None] + g[None, :]) / reg
    P = np.exp(np.clip(log_P, -500.0, 50.0))
    mass = float(P.sum())
    if mass <= 1e-12:
        return float("nan")
    return float(np.sum(P * M) / mass)


def _prf_from_pairs(n_p: int, n_g: int, pairs: list[tuple[int, int, float]]) -> tuple[float, float, float, float]:
    if n_p == 0 and n_g == 0:
        return 1.0, 1.0, 1.0, 0.0
    tp = len(pairs)
    fp = n_p - tp
    fn = n_g - tp
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-12)
    mean_d = float(np.mean([p[2] for p in pairs])) if pairs else float("nan")
    return pr, rc, f1, mean_d


def phase_matching(seed: int = 123) -> None:
    out_dir = OUT / "matching_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardedPatchDataset(str(COM_PROC), split="val")
    n = min(300, len(ds))
    sigmas = [0.0, 0.6, 1.0, 1.5]
    taus = [2.0, 3.0, 4.0, 6.0, 8.0, 10.0]

    rows = []
    diff_rows = []
    for display, slug in MODELS:
        ckpt = WIN_ROOT / slug / "gan_seg_best.pt"
        if not ckpt.is_file():
            continue
        model = load_benchmark_model(slug, str(ckpt), device)
        log(f"matching: {display}")
        for sig in sigmas:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
            # Cache pairwise distance matrices per patch
            patch_data: list[tuple[int, int, np.ndarray]] = []
            ot_costs: list[float] = []
            for i in range(n):
                img, mask = ds[i]
                gt = mask[0].numpy()
                with torch.no_grad():
                    x = img.unsqueeze(0).to(device)
                    if sig > 0:
                        x = x + torch.randn_like(x, generator=rng) * sig
                    logits = seg_logits_from_model(model, x)
                    pred = (logits > 0.0).float()[0, 0].cpu().numpy()
                pc = _centroids_from_bin(pred)
                gc = _centroids_from_bin(gt)
                dmat = cdist(pc, gc) if (len(pc) and len(gc)) else np.zeros((len(pc), len(gc)), dtype=np.float64)
                patch_data.append((len(pc), len(gc), dmat))
                # Compute unbalanced Sinkhorn OT on a subset (every 3rd patch) to keep runtime fast
                if i % 3 == 0 and len(pc) > 0 and len(gc) > 0 and len(pc) <= 400 and len(gc) <= 400:
                    c_ot = _sinkhorn_unbalanced_cost(dmat, reg=0.5, reg_m=10.0, n_iter=60)
                    if np.isfinite(c_ot):
                        ot_costs.append(c_ot)
            ot_mean = float(np.mean(ot_costs)) if ot_costs else float("nan")

            for tau in taus:
                stats = {m: {"f1": [], "pr": [], "rc": [], "err": [], "t": 0.0} for m in ("greedy_order", "greedy_sorted", "hungarian_pot")}
                for n_p, n_g, dmat in patch_data:
                    t0 = time.perf_counter()
                    p_go = _match_greedy_order(dmat, tau)
                    stats["greedy_order"]["t"] += time.perf_counter() - t0

                    t0 = time.perf_counter()
                    p_gs = _match_greedy_sorted(dmat, tau)
                    stats["greedy_sorted"]["t"] += time.perf_counter() - t0

                    t0 = time.perf_counter()
                    p_hu = _match_hungarian_partial_ot(dmat, tau)
                    stats["hungarian_pot"]["t"] += time.perf_counter() - t0

                    for m, pairs in (("greedy_order", p_go), ("greedy_sorted", p_gs), ("hungarian_pot", p_hu)):
                        pr, rc, f1, md = _prf_from_pairs(n_p, n_g, pairs)
                        stats[m]["pr"].append(pr)
                        stats[m]["rc"].append(rc)
                        stats[m]["f1"].append(f1)
                        if np.isfinite(md):
                            stats[m]["err"].append(md)

                for m in ("greedy_order", "greedy_sorted", "hungarian_pot"):
                    rows.append(
                        {
                            "model": display,
                            "noise_std": sig,
                            "tau_px": tau,
                            "matcher": m,
                            "f1": float(np.mean(stats[m]["f1"])),
                            "precision": float(np.mean(stats[m]["pr"])),
                            "recall": float(np.mean(stats[m]["rc"])),
                            "mean_loc_err_px": float(np.mean(stats[m]["err"])) if stats[m]["err"] else float("nan"),
                            "total_match_time_s": stats[m]["t"],
                            "sinkhorn_uot_cost_sub100": ot_mean,
                        }
                    )
                f1_go = float(np.mean(stats["greedy_order"]["f1"]))
                f1_gs = float(np.mean(stats["greedy_sorted"]["f1"]))
                f1_hu = float(np.mean(stats["hungarian_pot"]["f1"]))
                diff_rows.append(
                    {
                        "model": display,
                        "noise_std": sig,
                        "tau_px": tau,
                        "f1_greedy_order": f1_go,
                        "f1_greedy_sorted": f1_gs,
                        "f1_hungarian_pot": f1_hu,
                        "delta_hungarian_minus_greedy": f1_hu - f1_go,
                        "delta_hungarian_minus_sorted": f1_hu - f1_gs,
                        "sinkhorn_uot_cost_sub100": ot_mean,
                    }
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(out_dir / "matching_methods_full300.csv", rows)
    write_csv(out_dir / "matching_deltas.csv", diff_rows)

    # Ranking stability across (sig, tau) between greedy_order and hungarian_pot
    rank_rows = []
    for sig in sigmas:
        for tau in taus:
            sub = [r for r in diff_rows if r["noise_std"] == sig and r["tau_px"] == tau]
            if len(sub) < 3:
                continue
            go = [r["f1_greedy_order"] for r in sub]
            hu = [r["f1_hungarian_pot"] for r in sub]
            sp = spearmanr(go, hu).statistic
            kt = kendalltau(go, hu).statistic
            max_abs = max(abs(a - b) for a, b in zip(go, hu))
            rank_rows.append(
                {
                    "noise_std": sig,
                    "tau_px": tau,
                    "spearman_r": float(sp),
                    "kendall_tau": float(kt),
                    "max_abs_delta_f1": float(max_abs),
                }
            )
    write_csv(out_dir / "matching_ranking_stability.csv", rank_rows)
    log(f"Wrote matching comparison CSVs to {out_dir}")


def phase_downstream(seed: int = 123) -> None:
    out_corr = OUT / "physical_corruptions"
    out_corr.mkdir(parents=True, exist_ok=True)

    d_nn_val, scale_a = _load_nominal_scale()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardedPatchDataset(str(COM_PROC), split="val")
    n = min(300, len(ds))

    suites = [
        ("blur", [0.0, 0.5, 1.0, 1.5, 2.0]),
        ("poisson", [2.0, 5.0, 10.0, 20.0, 50.0]),
        ("contrast", [0.3, 0.5, 0.7, 1.0]),
        ("mixed", [0.0, 0.3, 0.6, 1.0]),
    ]

    corr_rows = []
    for display, slug in MODELS:
        ckpt = WIN_ROOT / slug / "gan_seg_best.pt"
        if not ckpt.is_file():
            continue
        model = load_benchmark_model(slug, str(ckpt), device)
        log(f"corruptions: {display}")
        for cname, sevs in suites:
            for sev in sevs:
                f1s, ious, ces, nes = [], [], [], []
                for i in range(n):
                    img, mask = ds[i]
                    gt = mask[0].numpy()
                    x = img.unsqueeze(0).to(device)
                    tr = torch.Generator(device=device)
                    tr.manual_seed(seed + i)
                    nr = np.random.default_rng(seed + i)
                    if not (cname in ("blur", "mixed") and sev == 0.0) and not (cname == "contrast" and sev == 1.0):
                        x = apply_corruption(x, cname, sev, tr, nr)
                    with torch.no_grad():
                        logits = seg_logits_from_model(model, x)
                        pred = (logits > 0.0).float()[0, 0].cpu().numpy()
                    _, _, f1 = centroid_metrics(pred, gt, 6.0)
                    f1s.append(f1)
                    ious.append(iou_np(pred, gt))
                    pc, gc = _centroids_from_bin(pred), _centroids_from_bin(gt)
                    if len(pc) and len(gc):
                        loc, *_ = greedy_match_distances(pc, gc, 6.0)
                        nn = nn_spacing_errors_matched(pc, gc, 6.0)
                        if len(loc):
                            ces.append(float(np.mean(loc)))
                        if len(nn):
                            nes.append(float(np.mean(nn)))
                ce_px = float(np.mean(ces)) if ces else float("nan")
                ne_px = float(np.mean(nes)) if nes else float("nan")
                corr_rows.append(
                    {
                        "model": display,
                        "corruption": cname,
                        "severity": sev,
                        "centroid_f1": float(np.mean(f1s)),
                        "iou": float(np.mean(ious)),
                        "mean_centroid_err_px": ce_px,
                        "mean_centroid_err_d_nn": ce_px / d_nn_val if np.isfinite(d_nn_val) else float("nan"),
                        "mean_centroid_err_nominal_A": ce_px * scale_a if np.isfinite(scale_a) else float("nan"),
                        "mean_nn_err_px": ne_px,
                        "mean_nn_err_d_nn": ne_px / d_nn_val if np.isfinite(d_nn_val) else float("nan"),
                        "mean_nn_err_nominal_A": ne_px * scale_a if np.isfinite(scale_a) else float("nan"),
                        "n_patches": n,
                    }
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(out_corr / "corruption_suite_full300.csv", corr_rows)
    log(f"Wrote {out_corr / 'corruption_suite_full300.csv'}")

    # Centroid threshold/tolerance sensitivity on HPO winners (reuse ce_reviewer_resolution)
    log("centroid_sensitivity: running task4 on HPO winners")
    from gan_seg import ce_reviewer_resolution as crr

    crr.RR = OUT
    crr.CKPT_BENCH = WIN_ROOT
    (OUT / "centroid_sensitivity").mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    crr.task4_centroid_sensitivity()


def phase_ptfe() -> None:
    log("ptfe: running JACS Pt/Fe held-out few-shot from HPO winners")
    from gan_seg import ce_reviewer_resolution as crr

    crr.RR = OUT
    crr.CKPT_BENCH = WIN_ROOT
    (OUT / "ptfe_heldout").mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints_ptfe_heldout").mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    crr.task5_ptfe_heldout()


def phase_foundry() -> None:
    log("foundry: running Foundry Wei few-shot from HPO winners")
    from gan_seg import ce_foundry_fewshot_final as cff

    cff.main([])


def phase_pos_weight(seed: int = 123) -> None:
    out_dir = OUT / "pos_weight_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardedPatchDataset(str(COM_PROC), split="val")

    entries: list[tuple[str, float, Path]] = []
    for slug in ("hybrid-nogan", "segformer"):
        win_ckpt = WIN_ROOT / slug / "gan_seg_best.pt"
        if win_ckpt.is_file():
            entries.append((slug, 18.0, win_ckpt))
        for pw in (1, 5, 10):
            matches = sorted(PW_ROOT.glob(f"{slug}__pw{pw}_*"))
            for m in matches:
                ck = m / "gan_seg_best.pt"
                if ck.is_file():
                    entries.append((slug, float(pw), ck))

    rows = []
    for slug, pw, ckpt in entries:
        tdir = ckpt.parent
        best_val, n_ep = _best_val_from_log(tdir / "train_log.jsonl")
        log(f"pos_weight eval: {slug} pw={pw} <- {ckpt.relative_to(ROOT)}")
        model = load_benchmark_model(slug, str(ckpt), device)
        for sig in GAUSS_LEVELS:
            pr, rc, f1 = evaluate_centroids_noisy(model, ds, device, 6.0, sig, n_samples=300, seed=seed)
            rows.append(
                {
                    "model": SLUG_TO_DISPLAY[slug],
                    "slug": slug,
                    "pos_weight": pw,
                    "best_val_loss": best_val,
                    "epochs_ran": n_ep,
                    "noise_std": sig,
                    "centroid_f1": f1,
                    "precision": pr,
                    "recall": rc,
                    "ckpt": str(ckpt.relative_to(ROOT)),
                }
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(out_dir / "pos_weight_gaussian_full300.csv", rows)
    pivot_map: dict[tuple[str, float], dict] = {}
    for r in rows:
        k = (r["model"], r["pos_weight"])
        if k not in pivot_map:
            pivot_map[k] = {
                "model": r["model"],
                "pos_weight": r["pos_weight"],
                "best_val_loss": r["best_val_loss"],
                "epochs_ran": r["epochs_ran"],
            }
        pivot_map[k][f"f1_sig{r['noise_std']:.1f}"] = r["centroid_f1"]
    write_csv(out_dir / "pos_weight_pivot.csv", sorted(pivot_map.values(), key=lambda x: (x["model"], x["pos_weight"])))
    log(f"Wrote {out_dir / 'pos_weight_gaussian_full300.csv'}")


def phase_summary() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Follow-Up Suite (HPO-Optimized Checkpoints)",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        "",
        "## Artifacts",
        "- **Greedy vs. Hungarian / Partial OT / Sinkhorn OT:**",
        "  - `matching_comparison/matching_methods_full300.csv`",
        "  - `matching_comparison/matching_deltas.csv`",
        "  - `matching_comparison/matching_ranking_stability.csv`",
        "- **Physical calibration & nominal Å/pm units:**",
        "  - `audits/physical_calibration.csv`",
        "  - `audits/physical_calibration_summary.json`",
        "  - `structural_errors_v2/downstream_metrics_v2.csv`",
        "  - `physical_corruptions/corruption_suite_full300.csv`",
        "- **Architecture-specific HPO, boundary check, Adam vs. AdamW, full re-eval:**",
        "  - `../hpo_selected.csv`",
        "  - `all_trials_robustness/all_trials_gaussian_pivot.csv`",
        "  - `physical_corruptions/corruption_suite_full300.csv`",
        "  - `centroid_sensitivity/`",
        "  - `ptfe_heldout/summary.csv`",
        "  - `foundry_fewshot/`",
        "- **`pos_weight = 18` justification & ablation:**",
        "  - `audits/class_balance_audit.csv`",
        "  - `pos_weight_ablation/pos_weight_pivot.csv`",
        "",
    ]

    cal_p = OUT / "audits" / "physical_calibration_summary.json"
    if cal_p.is_file():
        cal = json.loads(cal_p.read_text(encoding="utf-8"))
        lines += [
            "## Quick Key Numbers",
            f"- Nominal calibration (val median `d_NN` = {cal['median_d_nn_val_frames_px']:.2f} px, "
            f"assuming 3.96 Å): **{cal['nominal_angstrom_per_px_val']:.4f} Å/px** "
            f"({cal['nominal_pm_per_px_val']:.2f} pm/px); 6 px = **{cal['match_6px_fraction_of_d_nn_val']:.3f} d_NN**.",
        ]

    md_p = OUT / "matching_comparison" / "matching_deltas.csv"
    if md_p.is_file():
        drs = list(csv.DictReader(md_p.open(encoding="utf-8")))
        if drs:
            max_d = max(abs(float(r["delta_hungarian_minus_greedy"])) for r in drs)
            lines.append(f"- Max `|F1_Hungarian - F1_Greedy|` across all (model, σ, τ): **{max_d:.4f}**.")

    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote {OUT / 'SUMMARY.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("audits", "all_trials", "matching", "downstream", "ptfe", "foundry", "pos_weight", "summary"),
        required=True,
    )
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    if args.phase == "audits":
        phase_audits()
    elif args.phase == "all_trials":
        phase_all_trials(seed=args.seed)
    elif args.phase == "matching":
        phase_matching(seed=args.seed)
    elif args.phase == "downstream":
        phase_downstream(seed=args.seed)
    elif args.phase == "ptfe":
        phase_ptfe()
    elif args.phase == "foundry":
        phase_foundry()
    elif args.phase == "pos_weight":
        phase_pos_weight(seed=args.seed)
    elif args.phase == "summary":
        phase_summary()
    log(f"DONE phase={args.phase}")


if __name__ == "__main__":
    main()
