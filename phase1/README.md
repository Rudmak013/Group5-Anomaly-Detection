# Phase I: few-shot calibration of one-class defect detectors (research)

**Research question.** On four MVTec AD categories used as proxies for automotive part types, does post-hoc
calibration with k = 5, 10 or 20 labeled defect images, drawn from a calibration pool isolated from the test
set, raise defect recall at a pre-registered false-positive rate of 10 % compared with the uncalibrated detector
(k = 0), and does the gain hold under simulated lighting and viewpoint shift?

The exact protocol is in [`docs/phase1/METHOD.md`](../docs/phase1/METHOD.md). The changes after the
instructor's proposal feedback are in [`docs/phase1/FEEDBACK_RESPONSE.md`](../docs/phase1/FEEDBACK_RESPONSE.md).

## Scripts (run from the repository root)

| step | command | what it does | writes |
|---|---|---|---|
| 1 | `python -m phase1.make_splits` | frozen, leakage-checked splits (seed 0) | `splits/*.json` |
| 2 | `python -m phase1.run_reproduction --methods patchcore padim fastflow` | official split, k = 0, compares with published numbers | `results/phase1/reproduction.csv` |
| 3 | `python -m phase1.run_extension --methods patchcore padim --save-detectors` | k = 0/5/10/20 x 5 draws x 3 shifts, plus the unseen-defect-type protocol | `results/phase1/extension_raw.csv`, `extension_pixel.csv`, `compute_cost.csv` |
| 4 | `python -m phase1.summarize` | tables and figure | `results/phase1/summary.md`, `summary_*.csv`, `fig_recall_vs_k.png` |

Flags: `--categories metal_nut` (one category), `--no-pro` (skip the slow PRO metric), `--set key=value`.

## Models (our own PyTorch implementations, `defectad/models/`)

* **PatchCore** (Roth et al., CVPR 2022): WRN-50 layer2+3, 3x3 aggregation, 10 % greedy coreset, eq. 7 re-weighting.
* **PaDiM** (Defard et al., ICPR 2021): WRN-50 layer1-3, 550 random dims, per-position Gaussian.
* **FastFlow** (Yu et al., 2021): own 2D affine-coupling flow, 8 steps, on WRN-50 features.
* **Calibrator** (`defectad/calibrate.py`): logistic regression on 3 anomaly-map statistics (max, top 1 % mean,
  top 10 % mean), 4 parameters, C = 1, balanced class weights. The detector stays frozen.
* **Threshold:** split-conformal quantile on held-out training normals at alpha = 10 %.

## Results (Colab T4 GPU, 18 Nov 2026)

All files are in [`results/phase1/`](../results/phase1/); the readable tables are in `summary.md`.

| finding | number | file |
|---|---|---|
| PatchCore reproduced within 1.4 points of the paper | metal_nut 99.9 / 100, screw 98.4 / 97.0, cable 99.4 / 99.4, leather 100 / 100 | `reproduction.csv` |
| FastFlow fell short of the paper (WRN-50 instead of the paper's best backbone) | 4.7 to 21.7 points | `reproduction.csv` |
| PatchCore best on every metric (our split, no shift) | image AUROC 99.0, PRO 94.9 | `summary.md` |
| k = 5 labels raise PaDiM recall at ~10 % FPR (3 categories, leather excluded) | 55.7 % to 67.2 % (+11.5) | `summary_main.csv`, `extension_raw.csv` |
| PatchCore gains nothing from labels | 98.1 % to 97.5-97.8 % | same |
| Threshold does not transfer from training normals to test normals | realised FPR 29.8 % (leather 81 %), lighting 51.8 %, viewpoint 97.2 % | `summary.md` |
| Viewpoint hurts more than lighting | image AUROC 74.6 vs 94.8 (PatchCore) | `summary.md` |

The FastFlow few-shot run did not finish (Colab GPU limit), so the extension covers PatchCore and PaDiM.
