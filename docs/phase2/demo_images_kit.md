# Group 5 demo test images: what to upload and how to get them

## What kind of image the system takes
* **One photo of one part, from the top, on a plain background**, like the MVTec AD images it was trained on.
* **Same part type as the category you pick** in the app: `metal_nut`, `screw`, `cable` or `leather`.
  A screw photo checked as `metal_nut` will just come out FAIL, because the model only knows good metal nuts.
* **Format:** PNG, JPG/JPEG or BMP. Colour or grey both work (converted to RGB).
* **Size:** any. The system resizes to 256 x 256 and centre-crops 224 x 224 itself. Square images work best
  (MVTec originals are 1024 x 1024, screw/cable 700 x 700). Keep the part centred, since the edges get cropped.
* **Lighting** close to the training photos. Very different brightness gives a "capture warning".
* Random internet photos, phone photos of a real car part, or other MVTec classes are **out of scope**: the
  detector is one-class and only knows what a *good* part of that category looks like.

## Option A, fastest (your Mac, metal_nut only)
`~/Group5_Anomaly/sample_inputs/` already has **10 real MVTec metal_nut images (2 good + 2 of each defect type:
bent, color, flip, scratch)**. In VS Code run "7. Web app", open http://localhost:8501, choose `metal_nut`,
upload those images. Expected: the 2 good parts PASS, the 8 defective ones FAIL, each with a heat map.
Or batch: `python -m phase2.inspect_cli --category metal_nut --input sample_inputs --out results_local/inspect_demo`

## Option B, all 4 categories (Colab, about 15 min)
1. Open `Make_Demo_Images_Colab.ipynb` in Colab, T4 GPU.
2. Upload `group5-anomaly.zip` (in phase2_deliverables), your `kaggle.json`, and `make_demo_images.py`.
3. Run all. You get `demo_images.zip` with real images, plus PASS/REVIEW/FAIL and heat maps for each.

`make_demo_images.py` (also works on the Mac from the project folder) builds:
| folder | what | use in demo |
|---|---|---|
| `1_inspect/<category>/` | 3 good + 1 per defect type, all from the **test** split (never seen in fitting, calibration or thresholds) | "Inspect" tab |
| `2_recalibrate/<category>/` | 5 defects from the sealed calibration pool | "Add new defect examples" tab |
| `3_lighting_check/<category>/` | a good image made darker and brighter | shows the capture warning |
| `labels.csv` | ground truth for every file | to check verdicts live |
File names carry the truth, e.g. `screw__defect-thread_side__003.png`, `cable__good__012.png`.

On the Mac (needs the other 3 categories downloaded for more than metal_nut):
`python scripts/make_demo_images.py --categories metal_nut`

## Suggested demo order
1. Upload 1 good + 1 defective → PASS vs FAIL, point at the heat map on the defect.
2. Upload a darker/brighter good image → capture warning (the lighting limitation we report).
3. "Add new defect examples": upload the 5 recalibrate images → new thresholds in seconds, detector unchanged.
4. "Audit log" tab → every decision is logged.
