"""Turn the result CSVs into the exact numbers shown on the slides (presentation/deck_data.json).

    python presentation/make_deck_data.py --results results            # then: node presentation/build_deck.js

Every number in the deck comes from here. Methods/protocols missing from the CSVs are marked as not run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CATS = ["metal_nut", "screw", "cable", "leather"]
PUBLISHED = {"patchcore": [100.0, 97.0, 99.4, 100.0], "padim": [None] * 4, "fastflow": [100.0, 97.8, 100.0, 100.0]}
SETTINGS = [("native", 0, "k=0 native"), ("fusion", 0, "k=0 fusion"), ("fewshot", 5, "k=5"),
            ("fewshot", 10, "k=10"), ("fewshot", 20, "k=20")]


def r(x, d=1):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/phase1")
    ap.add_argument("--out", default=str(Path(__file__).with_name("deck_data.json")))
    a = ap.parse_args()
    R = Path(a.results)
    rep = pd.read_csv(R / "reproduction.csv")
    raw = pd.read_csv(R / "extension_raw.csv")
    pix = pd.read_csv(R / "extension_pixel.csv")
    cost = pd.read_csv(R / "compute_cost.csv")
    D = {"methods_run_extension": sorted(raw.method.unique().tolist())}

    D["reproduction"] = {}
    for m, g in rep.groupby("method"):
        g = g.set_index("category")
        D["reproduction"][m] = dict(
            ours=[r(g.loc[c, "image_auroc"]) if c in g.index else None for c in CATS], paper=PUBLISHED[m],
            pixel_auroc=r(g.pixel_auroc.mean()), pro=r(g.pro.mean()), mean_image_auroc=r(g.image_auroc.mean()),
            fit_s=r(g.fit_seconds.mean(), 0), ms=r(g.ms_per_image.mean(), 0))

    a_ = raw[raw.protocol == "all_types"]
    D["comparative"] = {}
    for m in D["methods_run_extension"]:
        nat = a_[(a_.method == m) & (a_["mode"] == "native")]
        p = pix[pix.method == m]
        sh = lambda s: nat[nat["shift"] == s]
        D["comparative"][m] = dict(
            auroc_none=r(100 * sh("none").image_auroc.mean()), auroc_light=r(100 * sh("lighting").image_auroc.mean()),
            auroc_view=r(100 * sh("viewpoint").image_auroc.mean()),
            pro_none=r(100 * p[p["shift"] == "none"].pro.mean()), pro_light=r(100 * p[p["shift"] == "lighting"].pro.mean()),
            pro_view=r(100 * p[p["shift"] == "viewpoint"].pro.mean()),
            pix_none=r(100 * p[p["shift"] == "none"].pixel_auroc.mean()),
            recall=r(100 * sh("none").recall.mean()), fpr=r(100 * sh("none").fpr.mean()),
            fpr_light=r(100 * sh("lighting").fpr.mean()), fpr_view=r(100 * sh("viewpoint").fpr.mean()),
            ms=r(cost[cost.method == m].ms_per_image.mean(), 0), fit_s=r(cost[cost.method == m].fit_seconds.mean(), 0))
        D["comparative"][m]["fpr_by_cat"] = {c: r(100 * sh("none")[sh("none").category == c].fpr.mean()) for c in CATS}
        D["comparative"][m]["auroc_by_cat"] = {c: r(100 * sh("none")[sh("none").category == c].image_auroc.mean()) for c in CATS}

    # Extension: no shift. Leather is reported separately because its threshold does not transfer (see slide 8).
    D["extension"] = {}
    base = a_[a_["shift"] == "none"]
    for m in D["methods_run_extension"]:
        rows = []
        for mode, k, lab in SETTINGS:
            g = base[(base.method == m) & (base["mode"] == mode) & (base.k == k)]
            g3 = g[g.category != "leather"]
            per_draw = g3.groupby("draw")[["recall", "fpr"]].mean()
            rows.append(dict(setting=lab, recall3=r(100 * per_draw.recall.mean()), recall3_sd=r(100 * per_draw.recall.std(ddof=0)),
                             fpr3=r(100 * per_draw.fpr.mean()), auroc4=r(100 * g.image_auroc.mean()),
                             auroc3=r(100 * g3.image_auroc.mean()),
                             leather_fpr=r(100 * g[g.category == "leather"].fpr.mean()),
                             leather_auroc=r(100 * g[g.category == "leather"].image_auroc.mean())))
        D["extension"][m] = rows
        # per-category, k=10 vs native
        D["extension"][m + "_bycat"] = {
            c: {lab: dict(recall=r(100 * base[(base.method == m) & (base.category == c) & (base["mode"] == mode) & (base.k == k)].recall.mean()),
                          fpr=r(100 * base[(base.method == m) & (base.category == c) & (base["mode"] == mode) & (base.k == k)].fpr.mean()))
                for mode, k, lab in SETTINGS} for c in CATS}

    nov = raw[(raw.protocol == "novel_type") & (raw.category != "leather")]
    D["novel"] = {}
    for m in D["methods_run_extension"]:
        g = nov[nov.method == m]
        D["novel"][m] = {lab: dict(recall=r(100 * g[(g["mode"] == mode) & (g.k == k)].recall.mean()),
                                   fpr=r(100 * g[(g["mode"] == mode) & (g.k == k)].fpr.mean()))
                         for mode, k, lab in SETTINGS if mode != "fusion"}
    Path(a.out).write_text(json.dumps(D, indent=1))
    print(json.dumps(D, indent=1))


if __name__ == "__main__":
    main()
