# Method and protocol (revised after instructor feedback)

This file is the single precise definition of what we run. The slides and report summarise it; if they
disagree, this file and `configs/default.yaml` win.

## 1. Problem framing

**What the study is.** A *few-shot calibration* study of *one-class* anomaly detectors on *industrial
inspection proxies* for automotive part types.

* The detectors (PatchCore, PaDiM, FastFlow) are trained **only on defect-free images** (one-class /
  unsupervised training). This part is unchanged from the literature.
* A small **post-hoc calibrator** is then fitted on the detector's outputs using defect-free images and
  **k labeled defective images** (k = 0, 5, 10, 20). The calibrator is supervised, so the complete system is
  *one-class detection + few-shot supervised calibration*. We no longer call the whole pipeline
  "unsupervised"; only the detector stage is.

**Research question.** On four MVTec AD categories used as proxies for automotive part types, does post-hoc
calibration with k = 5, 10 or 20 labeled defect images, drawn from a calibration pool isolated from the test
set, raise defect recall at a pre-registered false-positive rate of 10 % compared with the uncalibrated
detector (k = 0), and does the gain hold under simulated lighting and viewpoint shift?

**Hypotheses.** H1: recall at FPR 10 % rises with k, with diminishing returns after k = 10.
H2: viewpoint shift lowers recall more than lighting shift (as AeBAD found for PatchCore).
H3: for a defect *type* never shown to the calibrator, the gain is smaller than for seen types.

### Why k = 5, 10, 20
* **Line reality.** When a new failure mode appears, quality engineers can usually confirm a handful of
  parts within a shift; tens are realistic, hundreds are not (the regime of supervised detectors such as
  those on NCAT12-DET, which needed 23,766 boxes).
* **Coverage of defect types.** Our four categories have 4 to 8 defect types (metal_nut 4, screw 5,
  leather 5, cable 8). With a type-stratified pool, k = 5 is roughly one example per type, k = 10 two and
  k = 20 four to five. The ladder therefore asks "one, two or several examples per type?".
* **Statistical ceiling.** k must leave enough defective images to test on. A pool of 25 per category still
  leaves 67 to 94 defective test images; k = 20 uses 80 % of the pool, so k > 20 would require a larger pool
  and a smaller test set.
* **Model size.** The calibrator has 4 parameters (3 weights + bias). k = 5 is the smallest set for which a
  4-parameter model is meaningful at all; by k = 20 the usual rule of thumb (about 5 to 10 events per
  parameter) is met.

## 2. Data and splits (no defective test image is ever used for calibration)

**Primary dataset: MVTec AD**, four categories, reported as *proxies*, never as automotive parts:

| MVTec category | Automotive part type it stands in for | Why it is a fair proxy | Train normals | Test normals | Test defects (official) |
|---|---|---|---|---|---|
| metal_nut | nuts / fasteners (e.g. wheel and body fasteners) | machined metal, bent / flipped / scratched / colour defects | 220 | 22 | 93 (4 types) |
| screw | threaded fasteners | thread and head damage, random orientation | 320 | 41 | 119 (5 types) |
| cable | wire harness / cable assemblies | missing / swapped wires, cut insulation | 224 | 58 | 92 (8 types) |
| leather | interior trim (seat / steering-wheel leather) | colour, cut, fold, glue, poke | 245 | 32 | 92 (5 types) |

The other 11 MVTec categories (bottle, capsule, pill, toothbrush, hazelnut, transistor, zipper, carpet, grid,
tile, wood) are **not used**.

**Role of the other datasets.**
* **NCAT12-DET** (real car-body surface defects, boxes only, no defect-free training split): *not* used for
  the quantitative study. Used in Phase II only as a **qualitative domain-transfer check** of the inspection
  system on real car images (heat-map box vs annotated box), reported separately and never pooled with
  MVTec numbers.
* **NEU surface defects** (steel strip): **dropped**. Every image contains a defect, so it cannot train a
  one-class detector, and steel strip is not an automotive part. It remains in the related work only.

**Splits** (`phase1/make_splits.py`, seed 0, frozen in `splits/<category>.json`):

| role | source | used for | metal_nut | screw | cable | leather |
|---|---|---|---|---|---|---|
| normal_fit (70 %) | official train | fitting the detector | 154 | 224 | 157 | 172 |
| normal_calfit (15 %) | official train | calibrator, label 0; z-score statistics | 33 | 48 | 34 | 37 |
| normal_calthr (15 %) | official train | **threshold selection only** | 33 | 48 | 33 | 36 |
| defect_pool | official test defects, 25 per category, stratified by type | calibrator, label 1 (k drawn from here) | 25 | 25 | 25 | 25 |
| test | rest of official test | **evaluation only** | 22 + 68 | 41 + 94 | 58 + 67 | 32 + 67 |

* The pool is removed from the test set **before any experiment** and the same test set is used for every
  k, every draw and every method, so all numbers in a table are on identical images.
* `defectad/splits.py::check_isolation` asserts that no image appears in two roles; it runs every time a
  split is loaded and in the test suite.
* Test-time shift is applied only to the test images. Calibration stays in "lab" conditions, which is what a
  deployed line would have.
* The k defects for draw d are the first k items of a random permutation of the pool (seed = d), so the
  k = 5 set is inside the k = 10 set, which is inside the k = 20 set. 5 draws per k.
* For the reproduction (comparison with published numbers) we use the **official** full train/test split
  instead, because that is what the papers report.

## 3. The few-shot calibrator (what "adaptation" means here)

The calibrator **does not add defects to the detector**. The memory bank (PatchCore), the per-position
Gaussians (PaDiM) and the flow (FastFlow) are fitted on normal_fit and then frozen. The calibrator only
re-scores the anomaly map A(x) the frozen detector produces:

1. Statistics of the map: phi(x) = [max(A), mean of the top 1 % pixels, mean of the top 10 % pixels].
2. Standardise with the mean and standard deviation of phi over normal_calfit: z(x) = (phi(x) - mu) / sd.
3. Fit an L2-regularised logistic regression (C = 1, class_weight = balanced, fixed in advance) on
   normal_calfit (y = 0) and the k pool defects (y = 1). The calibrated score is s(x) = w . z(x) + b.

Why it can change recall at a fixed FPR: the native score uses only max(A). Small, low-contrast defects
(e.g. leather colour, cable cut_inner_insulation) raise the *area* of moderately high scores more than the
single maximum. The labeled defects tell the calibrator how much weight to give to max vs. area. A pure
threshold shift could not change recall at a fixed FPR, so we did not use one.

**Ablation ladder** (isolates the contribution of the labels):

| mode | k | score | what it isolates |
|---|---|---|---|
| native | 0 | detector's own image score | Phase I baseline |
| fusion | 0 | mean of z(x), no labels | gain from using three statistics without labels |
| fewshot | 5, 10, 20 | logistic score | gain from labeled defects on top of that |

**Novel defect type protocol (H3).** For each defect type T: fit the calibrator on k pool defects that
exclude T, then measure recall on test images of type T only (plus all test normals for the FPR).

## 4. Fixed-FPR threshold selection

* Target false-positive rate alpha = 10 %, fixed before running any test experiment.
* Score the n normal_calthr images (never seen by the detector or the calibrator).
* tau = the ceil((1 - alpha)(n + 1))-th smallest of those n scores (split-conformal quantile). An image is
  flagged defective iff s(x) > tau. For exchangeable normal images this bounds the expected FPR by alpha.
  With n = 33 this is the 31st smallest score.
* tau is recomputed for every (method, category, mode, k, draw), each time only from normal_calthr.
* We report **recall on the test defects at tau** (primary), the **realised test FPR** at tau (it can
  differ from 10 %, especially under shift, and that is itself a finding), image AUROC (threshold-free),
  and pixel AUROC / PRO (unchanged by calibration, so reported once per shift).
* Test normals are few (22 to 58), so one false alarm moves the realised FPR by 2 to 5 points. We average
  over 4 categories and 5 draws and report the spread.

Phase II uses the same rule twice: REVIEW above tau(10 %), FAIL above tau(5 %).

## 5. Reproduction targets

| method | our implementation | published image AUROC on our categories (metal_nut / screw / cable / leather) |
|---|---|---|
| PatchCore | `defectad/models/patchcore.py` (WRN-50 layer 2+3, 3x3 aggregation, 10 % greedy coreset, eq. 7 re-weighting) | 100 / 97.0 / 99.4 / 100 (PatchCore-10 %, Roth et al. 2022) |
| PaDiM | `defectad/models/padim.py` (WRN-50 layer 1-3, 550 random dims, per-position Gaussian) | mean over MVTec 95.3 (per-class image AUROC not reported in the paper) |
| FastFlow | `defectad/models/fastflow.py` (own 2D affine-coupling flow, 8 steps, alternating 3x3/1x1) | 100 / 97.8 / 100 / 100 (paper, per-class) - the paper's best per-class numbers are with CaiT, we use WRN-50, so expect a gap |
