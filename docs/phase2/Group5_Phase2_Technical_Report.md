---
title: "Phase II – AI System Technical Report"
subtitle: "AI-Based Visual Defect Detection in Automotive Manufacturing Using Anomaly Detection"
---

**Group 5 · COMP-8790 Topics in Applied AI · University of Windsor · Fall 2026** — Rudra Patel (110225020), Man Thakkar (110239585), Jesus (110236863), Mukesh Manikandan (110227192), Logesh J (110216418). Code, configs, results and reproduction steps: repository `group5-anomaly` (Phase I in `phase1/`, Phase II in `phase2/`).

# 1. System objective and connection to Phase I

**Problem.** Surface defects on parts such as fasteners, wire harnesses and interior trim must be caught before assembly, but labeled defect images are rare and new defect types appear after a line starts. We address this with one-class anomaly detection: the model learns what a *good* part looks like and flags deviations. Four MVTec AD categories serve as *proxies* for automotive part types (metal_nut = fasteners, screw = threaded fasteners, cable = wire harness, leather = interior trim); they are not automotive parts.

**Phase I findings that shaped the system** (Colab T4 run, 4 categories, `results/phase1/`):

| Phase I finding | Phase II design decision |
|---|---|
| PatchCore was best on every metric (99.0 % image AUROC, 94.9 % PRO, about 40 ms/image) and reproduced within 1.4 points of the paper | PatchCore is the frozen detector |
| k = 5 labeled defects raised PaDiM recall by 11.5 points; PatchCore did not gain | Few-shot calibration kept as an update tool for new defect types (default k = 10), refitted in seconds |
| A threshold set for 10 % FPR on training normals gave 29.8 % realised FPR (leather 81 %) | Three-way verdict with a human REVIEW band; every decision logged so the real FPR can be monitored |
| Viewpoint shift: image AUROC 74.6 %, FPR 97 % | Capture-condition warning; fixtured camera assumed |

**Objectives.** (1) Turn the Phase I method into an end-to-end system: image in; PASS / REVIEW / FAIL, heat map, defect box, capture warning and audit-log entry out. (2) Let an engineer add a new defect type from 5–20 confirmed examples without retraining. (3) Run on a laptop CPU in well under a second per image. (4) Measure it against a non-learned baseline and the uncalibrated detector, including success and failure cases.

# 2. System design and architecture

![Figure 1. System architecture. A: build path (once per part type). B: inspection path (every image). C: update path (new defect type). Green = reproduced Phase I detector; orange = Phase I extension.](architecture.png){width=100%}

**Components and workflow.** *A. Build* (`phase2/fit_system.py`): good training images (normal_fit, 70 % of train) pass through a frozen ImageNet Wide-ResNet-50-2; PatchCore stores a 10 % greedy coreset of the 1,024-d patch features as its memory bank. The calibrator is fitted on held-out good images (normal_calfit) plus k = 10 defects from a sealed calibration pool that is removed from the test set. Two conformal thresholds are set on a third disjoint set of good images (normal_calthr): τ_review at a 10 % and τ_fail at a 5 % false-alarm rate. The result is two files, `detector.pt` and `calibration.json`. *B. Inspect* (`phase2/system.py`, used by the Streamlit app `phase2/app.py` and the CLI `phase2/inspect_cli.py`): each image is processed as shown in Table 1. *C. Update* (app tab "Add new defect examples"): confirmed defects are scored by the frozen detector and only the calibrator and thresholds are refitted; the previous `calibration.json` is kept for rollback.

| Step | Data passed on | Module |
|---|---|---|
| Upload / folder | image, any size (PNG, JPG, BMP) | `app.py`, `inspect_cli.py` |
| Preprocess | tensor 3 × 224 × 224 (resize 256, centre-crop 224, ImageNet normalisation) | `defectad/data.py` |
| Frozen backbone | layer2 + layer3 features → 28 × 28 = 784 patch vectors of 1,024 values | `defectad/backbone.py` |
| PatchCore | nearest-neighbour distance of each patch to the memory bank → anomaly map, upsampled and blurred to 224 × 224 | `defectad/models/patchcore.py` |
| Calibrator | 3 map statistics (max, top-1 % mean, top-10 % mean), z-scored → score s = w·z + b | `defectad/calibrate.py` |
| Decision + outputs | PASS if s ≤ τ_review, REVIEW if s ≤ τ_fail, else FAIL; overlay, box, capture warning, audit-log row | `phase2/system.py` |

Table 1. Data flow for one image.

# 3. Implementation

**Models and algorithms.** All three Phase I detectors are our own PyTorch implementations on a frozen torchvision Wide-ResNet-50-2. PatchCore (Roth et al., 2022): layer2+3 features, 3 × 3 neighbourhood aggregation, 10 % k-center greedy coreset in a 128-d random projection, image score re-weighted as in the paper's eq. 7. The calibrator is an L2-regularised logistic regression (C = 1, balanced class weights) on three standardised map statistics, so it has 4 parameters; the detector is never changed. Thresholds use the split-conformal quantile τ = the ⌈(1−α)(n+1)⌉-th smallest score of n held-out good images. The capture check compares the mean brightness of the image with the calibration images and warns above 3 SD; it never changes the verdict. The defect box is the bounding box of the largest connected region of the normalised heat map above 0.5.

**Technologies.** Python 3.12, PyTorch 2 / torchvision, scikit-learn, NumPy, SciPy, Pillow, pandas, Streamlit (web UI), PyYAML (one config file for every setting), pytest (end-to-end smoke test on synthetic data). Experiments ran on Google Colab (T4 GPU); the live system runs on a MacBook Air (Apple M5, 16 GB, CPU only).

**Key decisions.** (1) *Frozen detector*: a wrong label can only affect the 4-parameter calibrator, never the memory bank. (2) *Leakage-free data*: frozen splits with an isolation assertion on every load (`defectad/splits.py`); thresholds come only from held-out good images. (3) *Three-way verdict*: the REVIEW band routes uncertain parts to a person, which Phase I showed is needed. (4) *Versioned calibration* with rollback and a note of who confirmed new defects. (5) *One shared library* (`defectad/`) for both phases, so the deployed system is exactly the method evaluated in Phase I.

# 4. Evaluation and results

**Setup.** `phase2/evaluate_system.py` runs every system on the untouched test split of the 4 part types (22–58 good and 67–94 defective images each, 25 defects per type removed beforehand into the calibration pool). All systems use the same rule: threshold at a 10 % false-alarm rate on the held-out good images. Compared systems: **B0**, a non-learned pixel-difference rule (blurred absolute difference to the mean good image, a conventional rule-based check); **B1**, the PatchCore detector without calibration; **A1**, an ablation that fuses the three map statistics without labels; and **S**, the full system (k = 10). Metrics: recall (defects caught), realised FPR (good parts flagged), precision, F1 and threshold-free image AUROC, without shift and under the Phase I lighting and viewpoint shifts. Run on 10 Dec 2026 on a MacBook Air (Apple M5 CPU).

| System (mean of 4 part types) | Recall | FPR | Precision | F1 | AUROC | FPR lighting | FPR viewpoint |
|---|---|---|---|---|---|---|---|
| B0 pixel-difference rule (no learning) | 25.4 | 33.6 | 53.4 | 0.260 | 45.0 | n/a | n/a |
| B1 PatchCore, uncalibrated (k = 0) | 98.6 | 29.8 | 87.9 | 0.926 | 99.0 | 51.8 | 97.2 |
| A1 + score fusion, no labels (k = 0) | 97.5 | 36.8 | 85.9 | 0.909 | 98.7 | 57.5 | 97.2 |
| **S full system (k = 10)** | 98.0 | 35.1 | 86.6 | 0.914 | 98.9 | 56.8 | 99.0 |

Table 2. System comparison (%, F1 as a fraction). Per-part-type rows: `results/phase2/system_eval.csv`.

**Interpretation.** (1) The learned one-class model is the substantive gain: PatchCore recalls 98.6 % of defects against 25.4 % for the pixel rule (AUROC 99.0 % vs 45.0 %). (2) Calibration with k = 10 does not improve PatchCore (F1 0.914 vs 0.926), which matches the Phase I result that labels help a weak detector but not a strong one; its role in the system is to let an engineer add a new defect type quickly. (3) The threshold is the weak point: the realised FPR is 35.1 % instead of 10 % (13.4 % without leather), and it rises to 57 % under lighting and 99 % under viewpoint shift, as predicted in Phase I.

| Part type (full system, no shift) | Good parts: PASS / REVIEW / FAIL | Defects: PASS / REVIEW / FAIL | Median latency |
|---|---|---|---|
| metal_nut (n = 22 good, 68 defective) | 95 / 0 / 5 | 1 / 0 / 99 | 52 ms |
| screw (n = 41 good, 94 defective) | 78 / 20 / 2 | 6 / 33 / 61 | 62 ms |
| cable (n = 58 good, 67 defective) | 86 / 3 / 10 | 0 / 1 / 99 | 63 ms |
| leather (n = 32 good, 67 defective) | 0 / 0 / 100 | 0 / 0 / 100 | 64 ms |

Table 3. Three-way verdicts on the test split and end-to-end latency per image (decode, preprocessing, detector, calibrator, overlay) on the laptop CPU.

**Representative successes.** On the 10 real metal_nut demo parts (2 good, 2 each of bent, color, flip, scratch) all 10 verdicts are correct: both good parts PASS (scores −3.5, −6.2) and all 8 defects FAIL (0.9 to 12.7; τ_fail = 0.39). On cable, all 67 test defects are flagged and all 8 defect types in the demo set FAIL while the 2 good parts PASS. The heat map lies on the defect (Figure 2), consistent with the Phase I pixel AUROC of 99.0 %.

![Figure 2. Real outputs of the system on the laptop: good metal_nut (PASS), scratched metal_nut and bent cable wire (FAIL, heat map on the defect); failures: good leather part flagged FAIL and a manipulated screw front that PASSes (input left, heat map right).](fig2.png){width=100%}

**Failures and their causes.** *(a) Leather false alarms:* every good leather test image FAILs although leather's AUROC is 100 %, so the ranking is perfect and only the threshold is wrong. The thresholds (τ_fail = −5.86) are set on training good images, and the test good images score higher: a shift between the calibration set and new good parts, which Phase I already showed (81 % FPR). Fix: re-estimate thresholds from recent good parts on the line and watch the realised FPR in the audit log. *(b) Missed subtle screw defects:* 6.4 % of screw defects PASS (e.g. manipulated_front, thread_side) and 33 % go to REVIEW. Screws lie at random orientations, so a small shape change looks like normal variation; the REVIEW band still sends a third of defects to a person. *(c) One faint metal_nut scratch* (1 of 68 defects) PASSes; scratches have the lowest scores of all metal_nut defects (0.9 and 1.3 in the demo set, just above τ_fail). *(d) Viewpoint shift* flags almost every good part (99 % FPR), because rotated patches are not in the memory bank of upright good parts; the system therefore assumes a fixtured camera.

# 5. Limitations and responsible AI considerations

**Limitations.** MVTec AD categories are proxies, not automotive parts, and the system has not been tested on a real line or on real car images (the planned NCAT12-DET check was not run). Thresholds drift on new good parts (leather), shift is only simulated, test sets are small (22–58 good images per type, so one false alarm moves FPR by 2–5 points), and each part type needs its own model and good images.

**Responsible AI.** *Safety and reliability:* a missed defect could reach a vehicle, so the system is a decision aid: uncertain parts go to REVIEW, a capture warning flags unusual images, and the README and app state that it is a research prototype, not a certified inspection device. *Explainability and transparency:* every verdict shows the heat map, the defect box, the score and both thresholds. *Accountability:* every decision is written to an audit log with the model version; calibration updates are versioned with a note of who confirmed the defects and can be rolled back. *Hallucination:* there is no generative model, so the system cannot invent content; its errors are classification errors, which we measure and report. *Privacy and security:* it runs offline on local hardware and processes only part images, with no personal data and no cloud API; calibration files should be write-protected because changing them changes decisions. *Fairness and misuse:* no people are scored; the main misuse risk is inspecting a part type the model was not built for, so the app offers only part types with a fitted model.

# 6. Computational and resource considerations

| Task | Hardware | Time / cost |
|---|---|---|
| Phase I experiments (PatchCore + PaDiM, 4 types, all shifts, 5 draws) | Colab T4 GPU (free) | about 30 min |
| Build the system for one part type | Colab T4 / Mac CPU | 21 s / 45–77 s |
| Full Phase II evaluation, 4 part types × 3 shifts | Mac CPU | 4 min 27 s |
| Inspect one image, end to end | Colab T4 / Mac CPU | 40 ms (detector only) / 62 ms median (p95 70 ms) |
| Recalibrate with new defect examples | Mac CPU | seconds (detector not retrained) |
| API or cloud costs | — | none: open-source libraries, free Colab, local laptop |

Table 4. Compute used. Hardware: Google Colab T4 GPU; MacBook Air, Apple M5, 16 GB RAM, CPU only, Python 3.12, PyTorch 2.

**Scalability.** The memory bank holds about 12,000 patch vectors of 1,024 values per part type (10 % coreset of 154 images × 784 patches), and nearest-neighbour search grows with it; many more good images would need a stronger coreset or approximate nearest-neighbour search. One model per part type makes storage and fitting grow linearly with the number of part types. At about 60 ms per image a single laptop core inspects roughly 16 parts per second, so a GPU or batching would be needed for faster lines. FastFlow was not used in the system partly because training took about 40–50 min per part type on a T4.

*References:* Bergmann et al., MVTec AD, CVPR 2019; Roth et al., PatchCore, CVPR 2022; Defard et al., PaDiM, ICPR 2021; Yu et al., FastFlow, arXiv:2111.07677; Angelopoulos & Bates, conformal prediction, arXiv:2107.07511.
