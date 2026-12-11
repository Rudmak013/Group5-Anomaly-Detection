"""Glue used by phase1/ scripts and phase2/fit_system.py: fit a detector, run it on a split, cache outputs."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .calibrate import map_stats
from .config import get_device, resolve
from .data import make_loader
from .models import build_detector
from .shifts import Shift


def set_seed(seed=0):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def fit_detector(method, records, cfg, log=print):
    device = get_device(cfg)
    set_seed(0)
    det = build_detector(method, cfg, device)
    t0 = time.perf_counter()
    bs = cfg["methods"][method].get("batch_size", cfg["runtime"]["batch_size"])
    det.fit(make_loader(records, cfg, shuffle=(method == "fastflow"), batch_size=bs))
    fit_s = time.perf_counter() - t0
    log(f"  fitted {method} on {len(records)} normal images in {fit_s:.1f}s")
    return det, fit_s


def run_detector(det, records, cfg, shift="none"):
    """-> dict(scores, maps, masks, labels, types, stats, sec_per_image)"""
    loader = make_loader(records, cfg, shift=Shift(shift, cfg["shift"]))
    t0 = time.perf_counter()
    scores, maps = det.predict(loader)
    dt = (time.perf_counter() - t0) / max(len(records), 1)
    masks = np.concatenate([m[:, 0].numpy() for _, m, _, _ in loader]) if any(r["mask"] for r in records) \
        else np.zeros_like(maps)
    return dict(scores=scores, maps=maps, masks=masks.astype(np.uint8),
                labels=np.array([r["label"] for r in records]),
                types=np.array([r["defect_type"] for r in records]),
                stats=map_stats(maps), sec_per_image=dt)


def save_detector(det, method, path, extra=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(method=method, state=det.state(), extra=extra or {}), path)


def load_detector(path, cfg):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    det = build_detector(blob["method"], cfg, get_device(cfg)).load_state(blob["state"])
    return det, blob


def results_dir(cfg, *parts):
    p = resolve(cfg["runtime"].get("results_dir", "results")).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def merge_csv(rows, path, methods, categories):
    """Write rows to path, KEEPING earlier rows for other methods/categories, so methods can be run in
    separate calls (e.g. PatchCore and PaDiM first, FastFlow later) without losing results."""
    import pandas as pd
    new = pd.DataFrame(rows)
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path)
        if "method" in old and "category" in old:
            old = old[~(old["method"].isin(methods) & old["category"].isin(categories))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
