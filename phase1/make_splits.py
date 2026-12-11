"""Step 1. Create the frozen, leakage-free splits for every category (run once).

    python -m phase1.make_splits
"""
import argparse

from defectad.config import load_config, parse_overrides, resolve
from defectad.splits import describe, make_split, save_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.set))
    print(f"{'category':10s} {'fit':>4s} {'calfit':>6s} {'calthr':>6s} {'pool':>5s} {'test_ok':>7s} {'test_def':>8s}")
    for cat in cfg["data"]["categories"]:
        sp = make_split(resolve(cfg["data"]["root"]), cat, cfg["splits"])
        save_split(sp, resolve(cfg["splits"]["dir"]))
        d = describe(sp)
        print(f"{cat:10s} {d['normal_fit']:4d} {d['normal_calfit']:6d} {d['normal_calthr']:6d} "
              f"{d['defect_pool']:5d} {d['test_normal']:7d} {d['test_defect']:8d}")
    print(f"Splits written to {cfg['splits']['dir']}/*.json. Isolation check passed (no image in two roles).")


if __name__ == "__main__":
    main()
