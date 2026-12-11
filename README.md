# AI-Based Visual Defect Detection in Automotive Manufacturing Using Anomaly Detection

**Group 5 · COMP-8790 Topics in Applied AI · University of Windsor · Fall 2026**
Rudra Patel · Man Thakkar · Jesus · Mukesh Manikandan · Logesh J

Research focus: **few-shot calibration of one-class defect detectors**, with four MVTec AD categories used as
*proxies* for automotive part types (metal_nut = fasteners, screw = threaded fasteners, cable = wire harness,
leather = interior trim). They are stand-ins, not automotive parts.

| | Phase I (research) | Phase II (working AI system) |
|---|---|---|
| Question / goal | Do k = 5, 10, 20 labeled defects, used only to calibrate a frozen one-class detector, raise recall at a fixed 10 % FPR, also under lighting and viewpoint shift? | Turn the Phase I findings into an end-to-end inspection system: part image in, PASS / REVIEW / FAIL + heat map + defect box + capture warning + audit log out |
| Code | [`phase1/`](phase1/) | [`phase2/`](phase2/) |
| How to run | [`phase1/README.md`](phase1/README.md) | [`phase2/README.md`](phase2/README.md) |
| Results | [`results/phase1/`](results/phase1/) | [`results/phase2/`](results/phase2/) |
| Docs | [`docs/phase1/`](docs/phase1/) (METHOD.md, FEEDBACK_RESPONSE.md) | [`docs/phase2/`](docs/phase2/) (technical report, architecture diagram) |
| Slides | [`presentation/phase1/`](presentation/phase1/) | [`presentation/phase2/`](presentation/phase2/) |

Both phases share one library, [`defectad/`](defectad/), so Phase II reuses the Phase I detector, calibrator
and threshold code directly instead of copying it.

![Phase II architecture](docs/phase2/architecture.png)

## Repository layout

```
defectad/              shared library (used by Phase I and Phase II)
  models/              our own PyTorch implementations: patchcore.py, padim.py, fastflow.py
  backbone.py          frozen ImageNet Wide-ResNet-50-2, intermediate features
  splits.py            frozen, leakage-checked splits (calibration pool isolated from test)
  calibrate.py         few-shot logistic calibrator + conformal fixed-FPR threshold
  metrics.py           image / pixel AUROC, PRO, recall and FPR at a threshold
  shifts.py            deterministic lighting / viewpoint test-time shift
phase1/                Phase I experiments: make_splits -> run_reproduction -> run_extension -> summarize
phase2/                Phase II system: system.py, fit_system.py, evaluate_system.py, inspect_cli.py, app.py, baselines.py
configs/               default.yaml (every setting), local_mac.yaml (laptop CPU), smoke.yaml (synthetic test)
data/README.md         dataset information and download
scripts/               dataset download, synthetic data, demo-image builder
notebooks/             run_all_colab.ipynb (reproduces everything on a Colab T4), Group5_Walkthrough.ipynb (step-by-step teaching notebook)
results/phase1/        Phase I results (Colab T4 run, 18 Nov 2026)
results/phase2/        Phase II evaluation results
sample_inputs/         example part images to try the system with
sample_outputs/        what the system returns for them (heat-map overlays, verdicts)
tests/                 end-to-end smoke test on synthetic data
docs/                  method, feedback response, Phase II technical report
presentation/          Phase I and Phase II slides and the scripts that build them
```

## 1. Installation

Python 3.10 to 3.12. Used on Google Colab (T4 GPU) and on a MacBook Air (CPU, Python 3.12).

```bash
git clone <this repository> group5-anomaly && cd group5-anomaly
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests                                # about 1 min on CPU, synthetic data: must say "4 passed"
```

The first real run downloads the ImageNet Wide-ResNet-50-2 weights from torchvision (about 270 MB).
No API keys and no paid services are used. There are no LLM prompts or agent workflows in this project.

## 2. Data

See [`data/README.md`](data/README.md). Short version: download MVTec AD (CC BY-NC-SA 4.0) and extract it so
that `data/mvtec_anomaly_detection/metal_nut/train/good/...` exists. Only `metal_nut`, `screw`, `cable` and
`leather` are used (about 1.3 GB). `python scripts/fetch_mvtec_kaggle.py` does this with a Kaggle token.

## 3. Configuration

Every number that affects a result is in [`configs/default.yaml`](configs/default.yaml) (splits, backbone,
method hyper-parameters, calibration, threshold, shifts, Phase II system settings). Pick another config with
`--config path.yaml` or the `DEFECTAD_CONFIG` environment variable, and override single keys with
`--set key=value`, for example `--set system.k=20`.

* `configs/default.yaml`: all 4 categories, GPU if available (the configuration of the reported results).
* `configs/local_mac.yaml`: laptop CPU, writes to `results_local/`.
* `configs/smoke.yaml`: tiny synthetic run for the tests only.

## 4. Reproduce the main results

```bash
# Phase I (about 30 min on a Colab T4 without FastFlow)
python -m phase1.make_splits
python -m phase1.run_reproduction --methods patchcore padim
python -m phase1.run_extension --methods patchcore padim --save-detectors
python -m phase1.summarize                                  # results/phase1/summary.md and fig_recall_vs_k.png

# Phase II
python -m phase2.fit_system                                 # phase2/artifacts/<category>/
python -m phase2.evaluate_system                            # results/phase2/
```

On Colab: open `notebooks/run_all_colab.ipynb`, choose a T4 GPU, upload this repository as
`group5-anomaly.zip` and your `kaggle.json`, and run all cells.

## 5. Run the system (demo)

```bash
streamlit run phase2/app.py                                 # http://localhost:8501
python -m phase2.inspect_cli --category metal_nut --input sample_inputs --out runs/demo
```

In the app: choose the part type in the sidebar, upload an image in **Inspect** and get the verdict, heat map,
defect box and calibrated score. **Add new defect examples** refits only the calibrator and thresholds from a
few confirmed defects (seconds, no retraining). **Audit log** lists every decision.

## 6. Main results

Phase I (Colab T4, 18 Nov 2026, [`results/phase1/summary.md`](results/phase1/summary.md)):

* PatchCore reproduced within 1.4 points of the published image AUROC (metal_nut 99.9 vs 100, screw 98.4 vs
  97.0, cable 99.4 vs 99.4, leather 100 vs 100) and was the best detector on every metric.
* k = 5 labeled defects raised PaDiM recall by 11.5 points at about 10 % FPR (3 categories, leather excluded).
  More labels did not help further, and PatchCore did not gain.
* A threshold set for 10 % FPR on training normals did not transfer: PatchCore's realised test FPR was
  29.8 % (81 % on leather), 51.8 % under lighting shift and 97 % under viewpoint shift.

Phase II: see [`phase2/README.md`](phase2/README.md) and [`results/phase2/`](results/phase2/).

## 7. Limitations

MVTec categories are proxies, not automotive parts. Shift is simulated. Test normals are few (22 to 58 per
category), so realised FPRs are noisy. This is a research prototype, not a certified inspection device.

## License and data

Code: for course use (COMP-8790). MVTec AD images: CC BY-NC-SA 4.0, Bergmann et al., CVPR 2019 / IJCV 2021;
the images in `sample_inputs/` and `sample_outputs/` are derived from MVTec AD under the same licence.
