# Dataset information

## Primary dataset: MVTec AD

* **Source:** MVTec Anomaly Detection dataset, Bergmann et al., CVPR 2019 and IJCV 2021. https://www.mvtec.com/company/research/datasets/mvtec-ad
* **Licence:** CC BY-NC-SA 4.0 (non-commercial; attribution; share-alike).
* **Used:** 4 of the 15 categories, as **proxies** for automotive part types (they are not automotive parts):

| MVTec category | Automotive part type it stands in for | Train normals | Test normals | Test defects (official) | Defect types |
|---|---|---|---|---|---|
| metal_nut | nuts / fasteners | 220 | 22 | 93 | bent, color, flip, scratch |
| screw | threaded fasteners | 320 | 41 | 119 | manipulated_front, scratch_head, scratch_neck, thread_side, thread_top |
| cable | wire harness / cable assemblies | 224 | 58 | 92 | 8 types (bent_wire, cable_swap, combined, cut_inner_insulation, cut_outer_insulation, missing_cable, missing_wire, poke_insulation) |
| leather | interior trim (seat / steering-wheel leather) | 245 | 32 | 92 | color, cut, fold, glue, poke |

The other 11 categories are not used.

## Download

Option A (Kaggle, used for our runs):
```bash
# put kaggle.json in ~/.kaggle/ (Kaggle > Settings > API > Create New Token)
python scripts/fetch_mvtec_kaggle.py
```
Option B: download from mvtec.com and extract so that this folder exists:
```
data/mvtec_anomaly_detection/metal_nut/train/good/000.png
data/mvtec_anomaly_detection/metal_nut/test/<defect_type>/000.png
data/mvtec_anomaly_detection/metal_nut/ground_truth/<defect_type>/000_mask.png
```
Only the 4 categories above are needed (about 1.3 GB). The images are not committed to this repository.

## Splits (no defective test image is used for calibration)

`python -m phase1.make_splits` (seed 0) writes frozen split files to `splits/<category>.json`:

| role | source | used for | metal_nut | screw | cable | leather |
|---|---|---|---|---|---|---|
| normal_fit (70 %) | official train | fitting the detector | 154 | 224 | 157 | 172 |
| normal_calfit (15 %) | official train | calibrator (label 0), z-score statistics | 33 | 48 | 34 | 37 |
| normal_calthr (15 %) | official train | threshold selection only | 33 | 48 | 33 | 36 |
| defect_pool | 25 official test defects per category, stratified by type | calibrator (label 1), k drawn from here | 25 | 25 | 25 | 25 |
| test | rest of official test | evaluation only | 22 + 68 | 41 + 94 | 58 + 67 | 32 + 67 |

`defectad/splits.py::check_isolation` asserts that no image appears in two roles every time a split is loaded.

## Other datasets

* **NCAT12-DET** (real car-body surface defects, bounding boxes only, no defect-free training split): cannot
  train a one-class detector, so it is not used for the quantitative study. A qualitative transfer check was
  planned for Phase II but not run.
* **NEU surface defects** (steel strip): dropped. Every image contains a defect, and steel strip is not an
  automotive part.

## Synthetic data (tests only)

`python scripts/make_synthetic_mvtec.py` makes a tiny MVTec-shaped synthetic set in `data/synthetic/` for the
smoke test. It is never used for results.
