"""Frozen, leakage-free splits (docs/METHOD.md section 2).

Official train normals  -> normal_fit (detector) | normal_calfit (calibrator, label 0) | normal_calthr (threshold)
Official test defects   -> defect_pool (calibration only, NEVER scored) | test
Official test normals   -> test (never used for fitting, calibration or threshold selection)
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from .data import list_category


def make_split(root, category, cfg_splits):
    rng = random.Random(f"{cfg_splits['seed']}-{category}")
    train, test = list_category(root, category)

    normals = train[:]
    rng.shuffle(normals)
    n = len(normals)
    n_fit = int(round(cfg_splits["normal_fit_frac"] * n))
    n_cal = int(round(cfg_splits["normal_calfit_frac"] * n))
    normal_fit = normals[:n_fit]
    normal_calfit = normals[n_fit:n_fit + n_cal]
    normal_calthr = normals[n_fit + n_cal:]

    # Stratified (round-robin over defect types) draw of the calibration defect pool.
    by_type = defaultdict(list)
    for r in test:
        if r["label"] == 1:
            by_type[r["defect_type"]].append(r)
    for t in by_type:
        rng.shuffle(by_type[t])
    pool, want, types = [], cfg_splits["defect_pool_per_category"], sorted(by_type)
    while len(pool) < want and any(by_type[t] for t in types):
        for t in types:
            if by_type[t] and len(pool) < want:
                pool.append(by_type[t].pop())
    pool_paths = {r["path"] for r in pool}
    test_kept = [r for r in test if r["path"] not in pool_paths]

    split = dict(category=category, normal_fit=normal_fit, normal_calfit=normal_calfit,
                 normal_calthr=normal_calthr, defect_pool=pool, test=test_kept,
                 official_train=train, official_test=test)
    check_isolation(split)
    return split


def check_isolation(split):
    """Hard assertion that no image appears in two roles. Runs every time a split is loaded."""
    roles = ["normal_fit", "normal_calfit", "normal_calthr", "defect_pool", "test"]
    seen = {}
    for role in roles:
        for r in split[role]:
            if r["path"] in seen:
                raise AssertionError(f"LEAK: {r['path']} in both {seen[r['path']]} and {role}")
            seen[r["path"]] = role
    assert all(r["label"] == 1 for r in split["defect_pool"])
    assert all(r["label"] == 0 for role in roles[:3] for r in split[role])


def save_split(split, out_dir):
    out = Path(out_dir) / f"{split['category']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))
    return out


def load_split(out_dir, category):
    split = json.loads((Path(out_dir) / f"{category}.json").read_text())
    check_isolation(split)
    return split


def describe(split):
    c = lambda key, lab=None: sum(1 for r in split[key] if lab is None or r["label"] == lab)
    return dict(category=split["category"], normal_fit=c("normal_fit"), normal_calfit=c("normal_calfit"),
                normal_calthr=c("normal_calthr"), defect_pool=c("defect_pool"),
                test_normal=c("test", 0), test_defect=c("test", 1))
