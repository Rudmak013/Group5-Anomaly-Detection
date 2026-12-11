"""Build the Phase II system artifacts for each category (detector + calibrator + thresholds).

Uses ONLY: normal_fit (detector), normal_calfit + k defects from defect_pool (calibrator), normal_calthr
(thresholds). The test split is untouched, so evaluate_system.py gives an unbiased estimate.

    python -m phase2.fit_system                 # method / k from configs/default.yaml -> system
    python -m phase2.fit_system --set system.k=20
"""
import argparse
import json

import numpy as np
from PIL import Image

from defectad.calibrate import Calibrator, fixed_fpr_threshold
from defectad.config import load_config, parse_overrides, resolve
from defectad.data import load_pil_as_tensor
from defectad.experiment import fit_detector, run_detector, save_detector
from defectad.splits import load_split
from phase1.run_extension import draw_order
from phase2.system import capture_stats


def build(cfg, category, log=print):
    S = cfg["system"]
    sp = load_split(resolve(cfg["splits"]["dir"]), category)
    det, fit_s = fit_detector(S["method"], sp["normal_fit"], cfg, log)
    calfit = run_detector(det, sp["normal_calfit"], cfg)
    calthr = run_detector(det, sp["normal_calthr"], cfg)
    pool = run_detector(det, sp["defect_pool"], cfg)
    idx = draw_order(pool["types"], 0, category)[:S["k"]]
    mode = "fewshot" if S["k"] > 0 else "native"
    cal = Calibrator(mode, cfg["calibration"]["C"]).fit(calfit["stats"], pool["stats"][idx] if S["k"] else None)
    thr = cal.score(calthr["stats"], calthr["scores"])
    tau_r, ok_r = fixed_fpr_threshold(thr, S["review_fpr"])
    tau_f, ok_f = fixed_fpr_threshold(thr, S["fail_fpr"])
    caps = np.array([capture_stats(load_pil_as_tensor(Image.open(r["path"]), cfg)[1]) for r in sp["normal_calfit"]])
    out = resolve(S["artifacts_dir"]) / category
    save_detector(det, S["method"], out / "detector.pt")
    meta = dict(category=category, method=S["method"], k=int(S["k"]), version=1,
                calibrator=cal.to_dict(), tau_review=tau_r, tau_fail=tau_f, tau_valid=bool(ok_r and ok_f),
                review_fpr=S["review_fpr"], fail_fpr=S["fail_fpr"],
                calibration_defects=[sp["defect_pool"][i]["path"] for i in idx],
                defect_stats=pool["stats"][idx].tolist(),
                normal_calfit_stats=calfit["stats"].tolist(), normal_calthr_stats=calthr["stats"].tolist(),
                heat_lo=float(np.median(calfit["maps"])), heat_hi=float(np.percentile(pool["maps"], 99.9)),
                capture=dict(mean_mu=float(caps[:, 0].mean()), mean_sd=float(caps[:, 0].std())),
                fit_seconds=fit_s)
    (out / "calibration.json").write_text(json.dumps(meta))
    log(f"  {category}: method={S['method']} k={S['k']} tau_review={tau_r:.3f} tau_fail={tau_f:.3f} -> {out}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.set))
    for c in a.categories or cfg["data"]["categories"]:
        build(cfg, c)


if __name__ == "__main__":
    main()
