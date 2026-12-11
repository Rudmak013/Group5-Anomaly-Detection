"""Phase II - end-to-end inspection system.

image -> preprocessing -> frozen detector (PatchCore by default, Phase I) -> anomaly map
      -> few-shot calibrator (Phase I extension) -> score -> PASS / REVIEW / FAIL (fixed-FPR thresholds)
      -> heat-map overlay + defect box + capture-condition check + audit log
"""
import csv
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from defectad.calibrate import Calibrator, fixed_fpr_threshold, map_stats
from defectad.config import get_device, resolve
from defectad.data import load_pil_as_tensor
from defectad.experiment import load_detector

VERDICTS = ("PASS", "REVIEW", "FAIL")


def colorize(heat):
    """[H,W] in [0,1] -> RGB uint8 using a simple perceptual ramp (no matplotlib dependency at runtime)."""
    import matplotlib
    cmap = matplotlib.colormaps["inferno"]
    return (cmap(np.clip(heat, 0, 1))[..., :3] * 255).astype(np.uint8)


def capture_stats(disp):
    g = disp.astype(np.float32).mean(-1) / 255.0
    return float(g.mean()), float(g.std())


class InspectionSystem:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = resolve(cfg["system"]["artifacts_dir"])
        self.device = get_device(cfg)
        self._cache = {}

    # ------------------------------------------------------------------ loading / saving
    def categories(self):
        return sorted(p.name for p in self.root.iterdir() if (p / "calibration.json").exists()) \
            if self.root.exists() else []

    def _load(self, category):
        if category not in self._cache:
            d = self.root / category
            det, _ = load_detector(d / "detector.pt", self.cfg)
            meta = json.loads((d / "calibration.json").read_text())
            self._cache[category] = (det, meta, Calibrator.from_dict(meta["calibrator"]))
        return self._cache[category]

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def inspect(self, image: Image.Image, category: str, source: str = "upload", log=True):
        t0 = time.perf_counter()
        det, meta, cal = self._load(category)
        x, disp = load_pil_as_tensor(image, self.cfg)
        native, maps = det.predict([(x, None, None, None)])
        heat_raw = maps[0]
        stats = map_stats(maps)
        score = float(cal.score(stats, native)[0])
        tr, tf = meta["tau_review"], meta["tau_fail"]
        verdict = "FAIL" if score > tf else "REVIEW" if score > tr else "PASS"

        # display normalisation: 0 at the median normal pixel level, 1 at the 99.9th pct of the defect pool maps
        lo, hi = meta["heat_lo"], meta["heat_hi"]
        heat = np.clip((heat_raw - lo) / max(hi - lo, 1e-8), 0, 1)
        overlay = (0.55 * disp + 0.45 * colorize(heat)).astype(np.uint8)
        box = self._box(heat) if verdict != "PASS" else None

        # capture-condition guard (Phase I finding: shift changes scores) - flags, never overrides the verdict
        b_mean, b_std = capture_stats(disp)
        ref = meta["capture"]
        z_b = (b_mean - ref["mean_mu"]) / max(ref["mean_sd"], 1e-6)
        warn = abs(z_b) > 3
        res = dict(category=category, verdict=verdict, score=score, tau_review=tr, tau_fail=tf,
                   method=meta["method"], k=meta["k"], version=meta["version"],
                   prob_defect=float(1 / (1 + np.exp(-score))) if meta["calibrator"]["mode"] == "fewshot" else None,
                   capture_warning=("Brightness is %.1f SD from the calibration images; lighting may differ from "
                                    "the line the model was calibrated on, so treat this verdict with care." % z_b)
                   if warn else None,
                   box=box, heat=heat, overlay=overlay, image=disp,
                   latency_ms=1000 * (time.perf_counter() - t0))
        if log:
            self._audit(res, source)
        return res

    @staticmethod
    def _box(heat, level=0.5):
        lab, n = ndimage.label(heat >= level)
        if n == 0:
            return None
        sizes = ndimage.sum(np.ones_like(heat), lab, range(1, n + 1))
        sl = ndimage.find_objects((lab == (1 + int(np.argmax(sizes)))).astype(int))[0]
        return [int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)]  # x0,y0,x1,y1

    def _audit(self, res, source):
        p = resolve(self.cfg["system"]["audit_log"])
        new = not p.exists()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp", "source", "category", "verdict", "score", "tau_review", "tau_fail",
                            "model_version", "capture_warning", "latency_ms"])
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), source, res["category"], res["verdict"],
                        f"{res['score']:.4f}", f"{res['tau_review']:.4f}", f"{res['tau_fail']:.4f}",
                        res["version"], bool(res["capture_warning"]), f"{res['latency_ms']:.0f}"])

    # ------------------------------------------------------------------ few-shot update (the Phase I finding, in use)
    def recalibrate(self, category, new_defect_images, note=""):
        """Add k' newly labeled defect images and refit ONLY the calibrator + thresholds (seconds, no retraining).
        The previous calibration is kept as calibration_<version>.json for rollback."""
        det, meta, _ = self._load(category)
        d = self.root / category
        stats_new = []
        for img in new_defect_images:
            x, _ = load_pil_as_tensor(img, self.cfg)
            _, maps = det.predict([(x, None, None, None)])
            stats_new.append(map_stats(maps)[0])
        defects = np.concatenate([np.array(meta["defect_stats"]), np.array(stats_new)])
        calfit, calthr = np.array(meta["normal_calfit_stats"]), np.array(meta["normal_calthr_stats"])
        cal = Calibrator("fewshot", self.cfg["calibration"]["C"]).fit(calfit, defects)
        thr_scores = cal.score(calthr)
        (d / f"calibration_{meta['version']}.json").write_text(json.dumps(meta))
        meta.update(calibrator=cal.to_dict(), defect_stats=defects.tolist(), k=len(defects),
                    tau_review=fixed_fpr_threshold(thr_scores, self.cfg["system"]["review_fpr"])[0],
                    tau_fail=fixed_fpr_threshold(thr_scores, self.cfg["system"]["fail_fpr"])[0],
                    version=meta["version"] + 1,
                    history=meta.get("history", []) + [dict(time=dt.datetime.now().isoformat(timespec="seconds"),
                                                            added=len(stats_new), note=note)])
        (d / "calibration.json").write_text(json.dumps(meta))
        self._cache.pop(category, None)
        return meta
