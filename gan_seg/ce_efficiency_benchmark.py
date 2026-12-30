"""Efficiency benchmark: parameter counts, inference latency and GPU memory."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from gan_seg.train_benchmark import get_model
from gan_seg.model_labels import HYBRID_STEMSEG

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results_communications_engineering" / "efficiency"

SPECS = [
    (HYBRID_STEMSEG, "hybrid-nogan"),
    ("Hybrid-NoTransformer", "hybrid-notransformer"),
    ("UNet", "unet"),
    ("DeepLabV3+", "deeplabv3plus"),
    ("SegFormer", "segformer"),
]


def count_params(m: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def latency_stats(
    model: torch.nn.Module,
    device: torch.device,
    batch: int,
    warmup: int,
    iters: int,
    h: int = 256,
    w: int = 256,
) -> dict:
    model.eval()
    x = torch.randn(batch, 1, h, w, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    for _ in range(warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times, dtype=np.float64) * 1000.0  # ms
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else float("nan")
    )
    return {
        "latency_mean_ms": float(arr.mean()),
        "latency_median_ms": float(np.median(arr)),
        "latency_std_ms": float(arr.std()),
        "latency_p95_ms": float(np.quantile(arr, 0.95)),
        "throughput_patches_per_s": float(batch * 1000.0 / arr.mean()),
        "peak_gpu_memory_mb": float(peak_mb),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hw_path = args.out_dir / "hardware_environment.txt"
    lines = [
        f"platform: {platform.platform()}",
        f"python: {platform.python_version()}",
        f"torch: {torch.__version__}",
        f"cuda_available: {torch.cuda.is_available()}",
        f"cuda: {torch.version.cuda}",
        f"device: {device}",
    ]
    if torch.cuda.is_available():
        lines.append(f"gpu_name: {torch.cuda.get_device_name(0)}")
        lines.append(f"gpu_memory_total_mb: {torch.cuda.get_device_properties(0).total_memory / 1024**2:.1f}")
    hw_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    complexity = []
    latency = []
    for display, slug in SPECS:
        # Latency and memory depend on the architecture only, so no trained weights are needed.
        model = get_model(slug, device)
        total, trainable = count_params(model)
        buf = sum(t.numel() * t.element_size() for t in model.state_dict().values()) / (1024**2)
        complexity.append(
            {
                "model": display,
                "total_parameters": total,
                "trainable_parameters": trainable,
                "state_dict_size_mb": round(buf, 3),
                "approx_param_size_mb": round(total * 4 / (1024**2), 3),
            }
        )
        for bs in (1,):
            stats = latency_stats(model, device, bs, args.warmup, args.iters)
            latency.append(
                {
                    "model": display,
                    "device": str(device),
                    "batch_size": bs,
                    "input_hw": "256x256",
                    "warmup": args.warmup,
                    "timed_iters": args.iters,
                    **stats,
                }
            )
            print(
                f"{display:22s} bs={bs} median={stats['latency_median_ms']:.2f} ms "
                f"p95={stats['latency_p95_ms']:.2f} peakMB={stats['peak_gpu_memory_mb']:.0f}",
                flush=True,
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for name, rows in (
        ("model_complexity.csv", complexity),
        ("inference_latency.csv", latency),
    ):
        path = args.out_dir / name
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {path}")

    (args.out_dir / "run_manifest.json").write_text(
        json.dumps({"device": str(device), "warmup": args.warmup, "iters": args.iters}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
