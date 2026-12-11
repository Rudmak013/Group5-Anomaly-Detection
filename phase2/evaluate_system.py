"""Phase II evaluation on the untouched test split (+ lighting / viewpoint shift).

Compares, at the same fixed-FPR rule (alpha = system.review_fpr):
  B0  pixel-difference rule (no learning)
  B1  Phase I detector, uncalibrated (k = 0, native score)
  A1  ablation: detector + unsupervised fusion (k = 0, no labels)
  S   full system: detector + few-shot calibrator (k = system.k)
Also reports the 3-way verdict distribution, end-to-end latency, and saves the worst failure cases.

    python -m phase2.evaluate_system
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image

from defectad.calibrate import Calibrator, fixed_fpr_threshold
from defectad.config import load_config, parse_overrides, resolve
from defectad.experiment import load_detector, run_detector
from defectad.metrics import image_auroc, operating_point
from defectad.shifts import SHIFTS
from defectad.splits import load_split
from phase2.baselines import PixelRule
from phase2.system import InspectionSystem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--n-failures", type=int, default=4)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.set))
    S = cfg["system"]
    alpha = S["review_fpr"]
    out = resolve(S["results_dir"]) if S.get("results_dir") else \
        resolve(cfg["runtime"].get("results_dir", "results")) / "phase2"
    (out / "failures").mkdir(parents=True, exist_ok=True)
    system = InspectionSystem(cfg)
    rows, verdict_rows, lat_rows = [], [], []
    for c in a.categories or cfg["data"]["categories"]:
        sp = load_split(resolve(cfg["splits"]["dir"]), c)
        art = resolve(S["artifacts_dir"]) / c
        det, _ = load_detector(art / "detector.pt", cfg)
        _, meta, cal_S = system._load(c)
        calfit = np.array(meta["normal_calfit_stats"]); calthr = run_detector(det, sp["normal_calthr"], cfg)

        # B0 pixel rule
        pr = PixelRule(cfg).fit(sp["normal_fit"])
        thr0, _ = pr.score(sp["normal_calthr"])
        tau0, _ = fixed_fpr_threshold(thr0, alpha)
        s0, _ = pr.score(sp["test"])
        lab = np.array([r["label"] for r in sp["test"]])
        rows.append(dict(category=c, shift="none", system="B0 pixel rule", image_auroc=image_auroc(lab, s0),
                         **operating_point(lab, s0, tau0)))

        systems = {"B1 detector k=0": Calibrator("native").fit(calfit),
                   "A1 detector + fusion (k=0)": Calibrator("fusion").fit(calfit),
                   f"S full system (k={meta['k']})": cal_S}
        for sh in SHIFTS:
            o = run_detector(det, sp["test"], cfg, shift=sh)
            for name, cal in systems.items():
                tau, _ = fixed_fpr_threshold(cal.score(calthr["stats"], calthr["scores"]), alpha)
                s = cal.score(o["stats"], o["scores"])
                rows.append(dict(category=c, shift=sh, system=name, image_auroc=image_auroc(o["labels"], s),
                                 **operating_point(o["labels"], s, tau)))
                if name.startswith("S ") and sh == "none":
                    v = np.where(s > meta["tau_fail"], "FAIL", np.where(s > meta["tau_review"], "REVIEW", "PASS"))
                    for lbl, name_l in ((0, "normal"), (1, "defective")):
                        sel = o["labels"] == lbl
                        verdict_rows.append(dict(category=c, truth=name_l, n=int(sel.sum()),
                                                 **{k: float((v[sel] == k).mean()) for k in ("PASS", "REVIEW", "FAIL")}))
                    # failure cases: highest-scoring normals (false alarms) and lowest-scoring defects (misses)
                    fp_idx = np.argsort(-np.where(o["labels"] == 0, s, -np.inf))[:a.n_failures]
                    fn_idx = np.argsort(np.where(o["labels"] == 1, s, np.inf))[:a.n_failures]
                    for kind, idxs in (("false_alarm", fp_idx), ("missed_defect", fn_idx)):
                        for j in idxs:
                            r = sp["test"][j]
                            res = system.inspect(Image.open(r["path"]), c, source="evaluation", log=False)
                            Image.fromarray(np.concatenate([res["image"], res["overlay"]], 1)).save(
                                out / "failures" / f"{c}_{kind}_{r['defect_type']}_{j}_{res['verdict']}.png")
        # end-to-end latency through the real system path (decode + preprocess + detector + calibrator + overlay)
        for r in sp["test"][:20]:
            lat_rows.append(dict(category=c, latency_ms=system.inspect(Image.open(r["path"]), c, log=False)["latency_ms"]))

    df = pd.DataFrame(rows); df.to_csv(out / "system_eval.csv", index=False)
    pd.DataFrame(verdict_rows).to_csv(out / "verdicts.csv", index=False)
    lat = pd.DataFrame(lat_rows); lat.to_csv(out / "latency.csv", index=False)
    summ = df.groupby(["system", "shift"])[["recall", "fpr", "precision", "f1", "image_auroc"]].mean()
    summ.to_csv(out / "system_eval_summary.csv")
    print(summ.round(3).to_string())
    print(f"\nlatency: median {lat.latency_ms.median():.0f} ms / image (p95 {lat.latency_ms.quantile(.95):.0f} ms)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
