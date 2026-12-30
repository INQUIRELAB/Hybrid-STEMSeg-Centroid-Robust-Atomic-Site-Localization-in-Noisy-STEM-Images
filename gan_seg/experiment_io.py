"""Save and load reproducible experiment configs (JSON)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def relative_path(path: str | Path) -> str:
    """Express a path relative to the repository root when it lies inside it."""
    root = Path(__file__).resolve().parents[1]
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def utc_date_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def build_run_name(
    dataset: str,
    model: str,
    decoder: str = "mask",
    seed: int = 42,
    date: str | None = None,
) -> str:
    """e.g. sm_bfo_com_unet_mask_seed42_<date>"""
    ds = Path(dataset).name if "/" in dataset or "\\" in dataset else dataset
    ds = ds.replace("data/processed/", "").replace("processed/", "")
    d = date or utc_date_stamp()
    return f"{ds}_{model}_{decoder}_seed{seed}_{d}"


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def save_config(path: str | Path, config: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")
    return p


def mask_train_resume_state(
    log_path: Path,
    val_key: str = "val_loss",
) -> tuple[int, float, int]:
    """
    Read train_log.jsonl for mask-only / benchmark training.
    Returns (start_epoch, best_val, epochs_no_improve) for early-stopping continuity.
    """
    import math

    if not log_path.is_file():
        return 0, math.inf, 0
    records: list[dict[str, Any]] = []
    with log_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        return 0, math.inf, 0

    def val_of(r: dict[str, Any]) -> float:
        if val_key in r:
            return float(r[val_key])
        val = r.get("val", {})
        if isinstance(val, dict) and "loss_total" in val:
            return float(val["loss_total"])
        raise KeyError(f"No validation loss in record keys: {list(r.keys())}")

    best_val = math.inf
    epochs_no_improve = 0
    for r in records:
        v = val_of(r)
        if v < best_val - 1e-4:
            best_val = v
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
    start_epoch = int(records[-1]["epoch"]) + 1
    return start_epoch, best_val, epochs_no_improve


def merge_config(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Shallow merge; nested dicts merged one level deep."""
    out = dict(base)
    for k, v in overrides.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out
