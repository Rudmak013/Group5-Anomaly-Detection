"""Render the slide 8 recall chart as a PNG so it shows in every viewer."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(here, "deck_data.json")))
E = D["extension"]
labels = [r["setting"] for r in E["padim"]]
series = [("PaDiM", [r["recall3"] for r in E["padim"]], "#E8541E"),
          ("PatchCore", [r["recall3"] for r in E["patchcore"]], "#5B6470")]

fig, ax = plt.subplots(figsize=(7.6, 2.6), dpi=250)
x = np.arange(len(labels)); w = 0.36
for i, (n, v, c) in enumerate(series):
    b = ax.bar(x + (i - 0.5) * w, v, w, label=n, color=c)
    ax.bar_label(b, fmt="%.1f", fontsize=8, color="#1F2328", padding=2)
ax.set_xticks(x, labels, fontsize=9, color="#5B6470")
ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
ax.tick_params(axis="y", labelsize=8, colors="#5B6470"); ax.tick_params(length=0)
ax.yaxis.grid(True, color="#E3E6EA", linewidth=0.6); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#D5D9DE")
ax.set_title("Recall (%) at the ≈10% FPR threshold, no shift (metal_nut, screw, cable)", fontsize=10, color="#1F2328", loc="left")
ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(os.path.join(here, "assets", "fig_recall_by_k.png"), facecolor="white")
