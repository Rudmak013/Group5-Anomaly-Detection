# Phase II: end-to-end defect inspection system

Part image in → **PASS / REVIEW / FAIL**, heat map, defect box, capture-condition warning and audit-log entry out.
Phase II reuses the Phase I code (`defectad/`): the reproduced **PatchCore** detector (frozen), the **few-shot
calibrator** and the **conformal fixed-FPR threshold** from the Phase I extension.

Technical report: [`docs/phase2/Group5_Phase2_Technical_Report.pdf`](../docs/phase2/Group5_Phase2_Technical_Report.pdf) ·
architecture: [`docs/phase2/architecture.png`](../docs/phase2/architecture.png) ·
slides: [`presentation/phase2/`](../presentation/phase2/)

![architecture](../docs/phase2/architecture.png)

## How Phase I motivates Phase II

| Phase I finding | Phase II design |
|---|---|
| PatchCore best on every metric (99.0 % image AUROC, 94.9 % PRO, ~40 ms/image on a T4) | PatchCore is the frozen detector |
| k = 5 labels raised PaDiM recall by 11.5 points, PatchCore did not gain | few-shot calibration kept as the update tool for new defect types (k = 10 by default) |
| 10 % FPR threshold gave 29.8 % realised FPR (leather 81 %) | three-way verdict with a human REVIEW band; audit log to monitor false alarms |
| viewpoint shift: AUROC 74.6 %, FPR 97 % | capture-condition warning; fixtured camera assumed |

## Files

| file | role |
|---|---|
| `system.py` | the pipeline: preprocess → detector → anomaly map → calibrator → verdict; heat map, box, capture check, audit log, `recalibrate()` |
| `fit_system.py` | builds `artifacts/<part type>/detector.pt` + `calibration.json` (detector, calibrator, thresholds) |
| `app.py` | Streamlit web app: Inspect, Add new defect examples, Audit log |
| `inspect_cli.py` | batch inspection of an image or folder → overlays + `verdicts.csv` |
| `evaluate_system.py` | evaluation on the untouched test split: B0 pixel rule, B1 uncalibrated detector, A1 fusion ablation, S full system; 3 shifts; verdicts; latency; failure cases |
| `baselines.py` | B0 pixel-difference rule (non-learned baseline) |

## Run

```bash
python -m phase2.fit_system                     # once per part type (~20 s on a T4, ~45-77 s on a laptop CPU)
streamlit run phase2/app.py                     # http://localhost:8501
python -m phase2.inspect_cli --category metal_nut --input sample_inputs --out runs/demo
python -m phase2.evaluate_system                # writes results/phase2/
```
On a laptop: `export DEFECTAD_CONFIG=configs/local_mac.yaml` first (CPU, writes to `results_local/`).
Settings in `configs/default.yaml` → `system:` (method, k, review_fpr = 0.10, fail_fpr = 0.05).

## Results (MacBook Air, Apple M5 CPU, 10 Dec 2026, 4 part types)

Full tables: [`results/phase2/`](../results/phase2/) (`system_eval.csv` per part type and shift, `system_eval_summary.csv`,
`verdicts.csv`, `latency_summary.csv`, `thresholds.csv`).

| system (mean of 4 part types, no shift) | recall | FPR | F1 | image AUROC |
|---|---|---|---|---|
| B0 pixel-difference rule | 25.4 % | 33.6 % | 0.260 | 45.0 % |
| B1 PatchCore, uncalibrated | 98.6 % | 29.8 % | 0.926 | 99.0 % |
| A1 + score fusion (no labels) | 97.5 % | 36.8 % | 0.909 | 98.7 % |
| **S full system (k = 10)** | **98.0 %** | **35.1 %** | **0.914** | **98.9 %** |

* The learned one-class model is the main gain over a rule-based check (recall 98.6 % vs 25.4 %).
* Calibration does not improve PatchCore (as in Phase I); it provides the fast update path.
* Threshold drift: FPR 35.1 % (13.4 % without leather), 56.8 % under lighting, 99.0 % under viewpoint shift.
* Verdicts (full system, no shift): metal_nut 95 % of good parts PASS and 99 % of defects FAIL; cable all
  defects flagged; screw 33 % of defects go to REVIEW and 6 % are missed; leather flags every good part.
* Demo set: 10 / 10 metal_nut sample parts correct. Latency: median 62 ms per image (p95 70 ms) end to end on CPU.

The CSV values in `results/phase2/` were copied from the laptop run and rounded to 4 decimals.
