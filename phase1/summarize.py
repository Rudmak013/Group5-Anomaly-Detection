"""Step 4. Aggregate results -> tables (markdown), figures (png) and results/summary.json (read by the deck builder).

    python -m phase1.summarize
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from defectad.config import load_config, resolve

LABEL = {("native", 0): "k=0 native", ("fusion", 0): "k=0 fusion", ("fewshot", 5): "k=5",
         ("fewshot", 10): "k=10", ("fewshot", 20): "k=20"}


def _clean(o):
    """NaN/inf -> null so the JSON is valid for the deck builder (JavaScript JSON.parse)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.floating, np.integer)):
        return _clean(o.item())
    return o


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    cfg = load_config(ap.parse_args().config)
    R = resolve(cfg["runtime"].get("results_dir", "results"))
    raw = pd.read_csv(R / "extension_raw.csv")
    a = raw[raw.protocol == "all_types"].copy()
    a["setting"] = [LABEL.get((m, k), f"{m} k={k}") for m, k in zip(a["mode"], a["k"])]

    # average over categories within each draw, then mean/std over draws
    per_draw = a.groupby(["method", "shift", "setting", "draw"])[["recall", "fpr", "image_auroc"]].mean()
    agg = per_draw.groupby(["method", "shift", "setting"]).agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    order = list(LABEL.values())
    agg["o"] = agg["setting"].map({s: i for i, s in enumerate(order)}).fillna(99)
    agg["so"] = agg["shift"].map({"none": 0, "lighting": 1, "viewpoint": 2})
    agg = agg.sort_values(["method", "so", "o"]).drop(columns=["o", "so"])
    agg.to_csv(R / "summary_main.csv", index=False)

    # gain vs native, per category (mean over draws) - for robustness of the finding
    cat = a.groupby(["method", "shift", "category", "setting"])["recall"].mean().unstack("setting")
    gains = {}
    for s in ("k=5", "k=10", "k=20", "k=0 fusion"):
        if s in cat:
            gains[s] = (cat[s] - cat["k=0 native"])
    gain_df = pd.DataFrame(gains).reset_index()
    gain_df.to_csv(R / "summary_gain_per_category.csv", index=False)

    md = ["# Extension results (recall at target FPR = %.0f%%)\n" % (100 * cfg["threshold"]["target_fpr"])]
    for (m, sh), g in agg.groupby(["method", "shift"], sort=False):
        md.append(f"\n## {m} - shift: {sh}\n\n| setting | recall | realised test FPR | image AUROC |\n|---|---|---|---|")
        for _, r in g.iterrows():
            md.append(f"| {r.setting} | {100*r.recall_mean:.1f} ± {100*np.nan_to_num(r.recall_std):.1f} | "
                      f"{100*r.fpr_mean:.1f} | {100*r.image_auroc_mean:.1f} |")

    nov = raw[raw.protocol == "novel_type"]
    if len(nov):
        nv = nov.groupby(["method", "mode", "k"])[["recall", "fpr"]].mean().reset_index()
        nv.to_csv(R / "summary_novel_type.csv", index=False)
        md.append("\n## Novel defect type (type held out of calibration), no shift\n\n| method | setting | recall on unseen type | test FPR |\n|---|---|---|---|")
        for _, r in nv.iterrows():
            md.append(f"| {r.method} | {r['mode']} k={int(r.k)} | {100*r.recall:.1f} | {100*r.fpr:.1f} |")

    pix = R / "extension_pixel.csv"
    if pix.exists():
        p = pd.read_csv(pix).groupby(["method", "shift"])[["pixel_auroc", "pro"]].mean().reset_index()
        p.to_csv(R / "summary_pixel.csv", index=False)
        md.append("\n## Localisation (independent of k)\n\n| method | shift | pixel AUROC | PRO |\n|---|---|---|---|")
        for _, r in p.iterrows():
            md.append(f"| {r.method} | {r['shift']} | {100*r.pixel_auroc:.1f} | {100*r.pro:.1f} |")
    (R / "summary.md").write_text("\n".join(md) + "\n")

    # figure: recall vs k
    methods = list(agg.method.unique())
    shifts = list(agg["shift"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.4), sharey=True, squeeze=False)
    xs = {"k=0 native": 0, "k=5": 5, "k=10": 10, "k=20": 20}
    for ax, m in zip(axes[0], methods):
        for sh in shifts:
            g = agg[(agg.method == m) & (agg["shift"] == sh) & agg.setting.isin(xs)]
            g = g.assign(x=g.setting.map(xs)).sort_values("x")
            ax.errorbar(g.x, 100 * g.recall_mean, yerr=100 * np.nan_to_num(g.recall_std), marker="o", capsize=3, label=sh)
        ax.set_title(m); ax.set_xlabel("labeled defects k"); ax.set_xticks([0, 5, 10, 20]); ax.grid(alpha=.3)
    axes[0][0].set_ylabel(f"recall @ FPR {100*cfg['threshold']['target_fpr']:.0f}% (%)")
    axes[0][-1].legend(title="test shift")
    fig.tight_layout(); fig.savefig(R / "fig_recall_vs_k.png", dpi=200)

    summary = dict(target_fpr=cfg["threshold"]["target_fpr"],
                   main=agg.to_dict(orient="records"),
                   gain_per_category=gain_df.to_dict(orient="records"))
    for name in ("reproduction.csv", "compute_cost.csv", "summary_pixel.csv", "summary_novel_type.csv"):
        if (R / name).exists():
            summary[name.replace(".csv", "")] = pd.read_csv(R / name).to_dict(orient="records")
    (R / "summary.json").write_text(json.dumps(_clean(summary), indent=1, default=float, allow_nan=False))
    print((R / "summary.md").read_text())
    print(f"wrote {R}/summary.json, summary.md, fig_recall_vs_k.png")


if __name__ == "__main__":
    main()
