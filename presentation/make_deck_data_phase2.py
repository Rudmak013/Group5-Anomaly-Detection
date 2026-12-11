"""Phase II deck data: reads the result CSVs and writes presentation/deck_data_phase2.json.
No number in the Phase II deck is typed by hand.

    python presentation/make_deck_data_phase2.py --phase1 results/phase1 --phase2 results/phase2
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default="results/phase1")
    ap.add_argument("--phase2", default="results/phase2")
    ap.add_argument("--out", default=str(Path(__file__).with_name("deck_data_phase2.json")))
    a = ap.parse_args()
    p1, p2 = Path(a.phase1), Path(a.phase2)

    # ---------------- Phase I facts that motivate Phase II
    main_ = pd.read_csv(p1 / "summary_main.csv")
    pix = pd.read_csv(p1 / "summary_pixel.csv")
    rep = pd.read_csv(p1 / "reproduction.csv")
    cost = pd.read_csv(p1 / "compute_cost.csv")
    raw = pd.read_csv(p1 / "extension_raw.csv")

    def m(method, shift, setting, col):
        r = main_[(main_.method == method) & (main_["shift"] == shift) & (main_.setting == setting)]
        return float(r[col].iloc[0])

    pc_native = raw[(raw.method == "patchcore") & (raw["mode"] == "native") & (raw.protocol == "all_types")]
    phase1 = dict(
        pc_auroc=m("patchcore", "none", "k=0 native", "image_auroc_mean"),
        pd_auroc=m("padim", "none", "k=0 native", "image_auroc_mean"),
        pc_pro=float(pix[(pix.method == "patchcore") & (pix["shift"] == "none")]["pro"].mean()),
        pc_fpr=m("patchcore", "none", "k=0 native", "fpr_mean"),
        pc_fpr_light=m("patchcore", "lighting", "k=0 native", "fpr_mean"),
        pc_fpr_view=m("patchcore", "viewpoint", "k=0 native", "fpr_mean"),
        pc_auroc_view=m("patchcore", "viewpoint", "k=0 native", "image_auroc_mean"),
        pc_auroc_light=m("patchcore", "lighting", "k=0 native", "image_auroc_mean"),
        leather_fpr=float(pc_native[(pc_native.category == "leather") & (pc_native["shift"] == "none")]["fpr"].mean()),
        pc_fit_s=float(cost[cost.method == "patchcore"].fit_seconds.mean()),
        pc_ms=float(cost[cost.method == "patchcore"].ms_per_image.mean()),
        pc_rep_max_gap=float(rep[rep.method == "patchcore"].delta_vs_published.abs().max()),
    )

    # ---------------- Phase II evaluation
    ev = pd.read_csv(p2 / "system_eval.csv")
    cats = sorted(ev.category.unique())
    summ = (ev.groupby(["system", "shift"])[["recall", "fpr", "precision", "f1", "image_auroc"]]
            .mean().reset_index().to_dict("records"))
    percat = ev.to_dict("records")
    verd = pd.read_csv(p2 / "verdicts.csv").to_dict("records") if (p2 / "verdicts.csv").exists() else []
    if (p2 / "latency.csv").exists():                     # per-image latencies written by evaluate_system
        lat = pd.read_csv(p2 / "latency.csv")
        med, p95 = float(lat.latency_ms.median()), float(lat.latency_ms.quantile(.95))
    else:                                                 # summary of the laptop run (results/phase2/latency_summary.csv)
        ls = pd.read_csv(p2 / "latency_summary.csv").set_index("category")
        med, p95 = float(ls.loc["all", "latency_median_ms"]), float(ls.loc["all", "latency_p95_ms"])
    out = dict(phase1=phase1, categories=cats, summary=summ, percat=percat, verdicts=verd,
               latency_median_ms=med, latency_p95_ms=p95)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(phase1, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
