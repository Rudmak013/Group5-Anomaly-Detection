"""Step 3. Extension experiment: few-shot CALIBRATION of frozen one-class detectors, under test-time shift.

Research question (docs/METHOD.md section 1):
  On MVTec AD categories used as proxies for automotive part types, does post-hoc calibration with
  k = 5, 10, 20 labeled defect images (taken from an isolated calibration pool) raise defect recall at a
  pre-registered false-positive rate of 10%, relative to the uncalibrated detector (k = 0), and does the gain
  survive lighting and viewpoint shift?

For every method x category:
  1. fit the detector on normal_fit only (defects never touch the detector)
  2. run it once on normal_calfit, normal_calthr, defect_pool and on the test set under each shift
  3. for each scoring mode / k / draw: fit the calibrator, pick tau on normal_calthr, evaluate on test
Pixel metrics (pixel AUROC, PRO) do not depend on k (the calibrator never touches the map) and are reported
once per method x category x shift.

    python -m phase1.run_extension --methods patchcore padim fastflow
"""
import argparse

import numpy as np
import pandas as pd

from defectad.calibrate import Calibrator, fixed_fpr_threshold
from defectad.config import load_config, parse_overrides, resolve
from defectad.experiment import fit_detector, merge_csv, results_dir, run_detector, save_detector
from defectad.metrics import image_auroc, operating_point, pixel_auroc, pro_score
from defectad.shifts import SHIFTS
from defectad.splits import describe, load_split


def draw_order(pool_types, draw, category):
    """Nested draws: one random permutation of the pool per draw; k-shot set = first k items.
    So the k=5 set is contained in the k=10 set, which is contained in the k=20 set (lower-variance curve)."""
    rng = np.random.default_rng([draw, sum(map(ord, category))])
    return rng.permutation(len(pool_types))


def evaluate(cal, tau, o, protocol, base, extra_mask=None):
    s = cal.score(o["stats"], o["scores"])
    labels = o["labels"]
    keep = np.ones(len(labels), bool) if extra_mask is None else extra_mask
    op = operating_point(labels[keep], s[keep], tau)
    return dict(base, protocol=protocol, image_auroc=image_auroc(labels[keep], s[keep]), **op)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--methods", nargs="+", default=["patchcore", "padim", "fastflow"])
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--shifts", nargs="*", default=list(SHIFTS))
    ap.add_argument("--no-pro", action="store_true")
    ap.add_argument("--no-novel", action="store_true", help="skip the leave-one-defect-type-out protocol")
    ap.add_argument("--save-detectors", action="store_true", help="keep fitted detectors for Phase II reuse")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.set))
    cats = a.categories or cfg["data"]["categories"]
    alpha = cfg["threshold"]["target_fpr"]
    ks, draws, C = cfg["calibration"]["ks"], cfg["calibration"]["draws"], cfg["calibration"]["C"]
    out_dir = results_dir(cfg)
    rows, pix_rows, cost_rows = [], [], []

    for m in a.methods:
        for c in cats:
            sp = load_split(resolve(cfg["splits"]["dir"]), c)
            print(f"[extension] {m} / {c}  {describe(sp)}")
            det, fit_s = fit_detector(m, sp["normal_fit"], cfg)
            if a.save_detectors:
                save_detector(det, m, out_dir / "detectors" / f"{m}_{c}.pt")
            calfit = run_detector(det, sp["normal_calfit"], cfg)
            calthr = run_detector(det, sp["normal_calthr"], cfg)
            pool = run_detector(det, sp["defect_pool"], cfg)
            tests = {sh: run_detector(det, sp["test"], cfg, shift=sh) for sh in a.shifts}
            cost_rows.append(dict(method=m, category=c, fit_seconds=fit_s,
                                  ms_per_image=1000 * tests["none"]["sec_per_image"]))
            np.savez_compressed(out_dir / f"outputs_{m}_{c}.npz",
                                **{f"{name}_{key}": v[key] for name, v in
                                   [("calfit", calfit), ("calthr", calthr), ("pool", pool)] +
                                   [(f"test_{sh}", o) for sh, o in tests.items()]
                                   for key in ("scores", "stats", "labels", "types")})

            for sh, o in tests.items():
                pix_rows.append(dict(method=m, category=c, shift=sh,
                                     pixel_auroc=pixel_auroc(o["masks"], o["maps"]),
                                     pro=float("nan") if a.no_pro else pro_score(o["masks"], o["maps"])))

            # ---- k = 0 baselines -------------------------------------------------------------------
            for mode in ("native", "fusion"):
                cal = Calibrator(mode, C).fit(calfit["stats"])
                tau, ok = fixed_fpr_threshold(cal.score(calthr["stats"], calthr["scores"]), alpha)
                for sh, o in tests.items():
                    base = dict(method=m, category=c, shift=sh, mode=mode, k=0, draw=0, tau=tau, tau_valid=ok)
                    rows.append(evaluate(cal, tau, o, "all_types", base))

            # ---- k > 0 few-shot calibration ----------------------------------------------------------
            types = pool["types"]
            for d in range(draws):
                order = draw_order(types, d, c)
                for k in [k for k in ks if k > 0]:
                    idx = order[:k]
                    cal = Calibrator("fewshot", C, seed=d).fit(calfit["stats"], pool["stats"][idx])
                    tau, ok = fixed_fpr_threshold(cal.score(calthr["stats"]), alpha)
                    for sh, o in tests.items():
                        base = dict(method=m, category=c, shift=sh, mode="fewshot", k=k, draw=d, tau=tau,
                                    tau_valid=ok, n_types_seen=len(set(types[idx])))
                        rows.append(evaluate(cal, tau, o, "all_types", base))

                    # novel defect type: calibrate WITHOUT type T, measure recall on test images of type T only
                    if a.no_novel:
                        continue
                    for T in sorted(set(types)):
                        idx_T = [i for i in order if types[i] != T][:k]
                        cal_T = Calibrator("fewshot", C, seed=d).fit(calfit["stats"], pool["stats"][idx_T])
                        tau_T, ok_T = fixed_fpr_threshold(cal_T.score(calthr["stats"]), alpha)
                        o = tests["none"]
                        keep = (o["types"] == T) | (o["labels"] == 0)
                        base = dict(method=m, category=c, shift="none", mode="fewshot", k=k, draw=d,
                                    tau=tau_T, tau_valid=ok_T, heldout_type=T)
                        rows.append(evaluate(cal_T, tau_T, o, "novel_type", base, keep))
            # native recall per type (reference for the novel-type protocol)
            cal0 = Calibrator("native", C).fit(calfit["stats"])
            tau0, ok0 = fixed_fpr_threshold(cal0.score(calthr["stats"], calthr["scores"]), alpha)
            for T in sorted(set(types)):
                o = tests["none"]
                keep = (o["types"] == T) | (o["labels"] == 0)
                base = dict(method=m, category=c, shift="none", mode="native", k=0, draw=0, tau=tau0,
                            tau_valid=ok0, heldout_type=T)
                rows.append(evaluate(cal0, tau0, o, "novel_type", base, keep))

            # checkpoint after every method x category
            merge_csv(rows, out_dir / "extension_raw.csv", a.methods, cats)
            merge_csv(pix_rows, out_dir / "extension_pixel.csv", a.methods, cats)
            merge_csv(cost_rows, out_dir / "compute_cost.csv", a.methods, cats)
    print(f"wrote {out_dir}/extension_raw.csv, extension_pixel.csv, compute_cost.csv")


if __name__ == "__main__":
    main()
