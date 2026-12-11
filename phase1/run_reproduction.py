"""Step 2. Reproduction on the OFFICIAL MVTec AD protocol (k = 0): fit on all official train normals,
evaluate on the full official test set. These numbers are compared with the papers' reported values.

    python -m phase1.run_reproduction --methods patchcore padim fastflow
"""
import argparse


from defectad.config import load_config, parse_overrides, resolve
from defectad.data import list_category
from defectad.experiment import fit_detector, merge_csv, results_dir, run_detector
from defectad.metrics import image_auroc, pixel_auroc, pro_score

# Published per-category image AUROC (%) - from the papers / their supplementary tables (see docs/METHOD.md).
PUBLISHED_IMAGE_AUROC = {
    "patchcore": {"metal_nut": 100.0, "screw": 97.0, "cable": 99.4, "leather": 100.0},
    "padim": {"metal_nut": None, "screw": None, "cable": None, "leather": None},  # paper reports class-wise
    "fastflow": {"metal_nut": 100.0, "screw": 97.8, "cable": 100.0, "leather": 100.0},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--methods", nargs="+", default=["patchcore", "padim", "fastflow"])
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--no-pro", action="store_true", help="skip PRO (slowest metric)")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.set))
    cats = a.categories or cfg["data"]["categories"]
    rows = []
    for m in a.methods:
        for c in cats:
            print(f"[reproduction] {m} / {c}")
            train, test = list_category(resolve(cfg["data"]["root"]), c)
            det, fit_s = fit_detector(m, train, cfg)
            o = run_detector(det, test, cfg)
            pub = PUBLISHED_IMAGE_AUROC.get(m, {}).get(c)
            row = dict(method=m, category=c, n_train=len(train), n_test=len(test),
                       image_auroc=100 * image_auroc(o["labels"], o["scores"]),
                       pixel_auroc=100 * pixel_auroc(o["masks"], o["maps"]),
                       pro=float("nan") if a.no_pro else 100 * pro_score(o["masks"], o["maps"]),
                       published_image_auroc=pub, fit_seconds=fit_s, ms_per_image=1000 * o["sec_per_image"])
            row["delta_vs_published"] = (row["image_auroc"] - pub) if pub is not None else None
            print("   ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
            rows.append(row)
    out = results_dir(cfg) / "reproduction.csv"
    merge_csv(rows, out, a.methods, cats)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
