"""Builds Group5_Walkthrough.ipynb: a self-contained, step-by-step teaching notebook."""
import sys
from pathlib import Path

import nbformat as nbf
import pandas as pd

RES = Path(sys.argv[1])          # folder with the real result CSVs from the Nov 18 Colab run
PERCAT = Path(sys.argv[2])       # per-category summary derived from extension_raw.csv
OUT = Path(sys.argv[3])

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ------------------------------------------------------------------------------------------------
md(r"""
# AI-Based Visual Defect Detection in Automotive Manufacturing Using Anomaly Detection
### Research focus: few-shot calibration of one-class defect detectors
**COMP-8790 Topics in Applied AI, Group 5 — step-by-step code walkthrough**

This notebook shows **every step of our pipeline as runnable code**, with an explanation before each step and the
intermediate output after it. Nothing important is hidden inside an imported package: the data loader, the splits,
both detectors (PatchCore and PaDiM), the calibrator, the threshold rule and every metric are written out below.

| # | Section | What you will see |
|---|---|---|
| 1 | Setup and configuration | every hyper-parameter in one place |
| 2 | The data (MVTec AD as proxies for automotive parts) | file counts, defect types, example images and masks |
| 3 | Preprocessing | the exact transform, tensor shapes, before/after images |
| 4 | Leakage-free splits | which image is used for what, and an assertion that no image is used twice |
| 5 | The frozen backbone (Wide-ResNet-50) | feature-map shapes from each layer |
| 6 | Model 1: **PatchCore** | memory bank, coreset reduction, nearest-neighbour scoring |
| 7 | Model 2: **PaDiM** | one Gaussian per patch position, Mahalanobis scoring |
| 8 | Anomaly maps | heat-maps for normal and defective parts, both models side by side |
| 9 | Comparing the two models | ROC curves, score distributions, AUROC / pixel AUROC / PRO, comparison with the published papers |
| 10 | Our extension: few-shot calibrator | the 3 map statistics, z-scores, the 4-parameter logistic |
| 11 | Fixed false-positive-rate threshold | conformal quantile on held-out normals |
| 12 | The comparison experiment | native vs fusion vs k = 5 / 10 / 20 labels, under lighting and viewpoint shift |
| 13 | Full results of our complete 4-category run | reproduction table, extension tables and plots, per category |
| 14 | Conclusions and limitations | what the numbers do and do not show |

**How to run:** in Colab choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*.
With one category (default `metal_nut`) the whole notebook takes about 10 minutes on a T4.
Section 13 does not need the GPU: it reads the numbers of our full run, which are embedded in the notebook.
""")

md(r"""
### The pipeline in one picture

```
 image of a part
   │  resize 256, crop 224, ImageNet normalisation
   ▼
 frozen Wide-ResNet-50 (ImageNet weights, not trained)
   │  grid of patch descriptors
   ▼
 STAGE 1: one-class detector (PatchCore or PaDiM)
   │  fitted on defect-free images ONLY
   │  output: anomaly map A(x), one score per patch
   ▼
 STAGE 2: few-shot calibrator (our extension)
   │  fitted on normals + k = 5/10/20 labeled defects
   │  3 map statistics -> 4-parameter logistic -> s(x)
   ▼
 decision: DEFECT if s(x) > tau, else OK
    (tau chosen on held-out normals for 10 % false alarms)
```

* **Stage 1 – one-class detector.** Learns what a *normal* part looks like. It never sees a defect.
* **Stage 2 – few-shot calibrator (our extension).** A tiny supervised model (3 weights + 1 bias) that re-scores the
  detector's output using k = 5, 10 or 20 labeled defective images. The detector itself is **frozen**.
* So the complete system is *one-class detection + few-shot supervised calibration* (not "unsupervised").
* **Research question:** does the calibrator raise defect **recall at a fixed false-positive rate of 10 %**, and does
  the gain survive lighting and viewpoint changes?
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 1. Setup and configuration
Colab already has PyTorch, torchvision, scikit-learn and matplotlib. We only fix random seeds and choose the device.
""")
code(r"""
import os, math, json, time, random, tarfile, warnings
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.models as tvm
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
COLORS = {"patchcore": "#2a78d6", "padim": "#eb6834", "fastflow": "#1baf7a"}   # one fixed colour per model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0); random.seed(0)
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| device:", DEVICE)
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
""")

md(r"""
**Every number that affects a result is in this one dictionary.** The values are the ones fixed in our method
document *before* we looked at any test result (pre-registered), and they are the same values our full run used.
""")
code(r"""
CFG = dict(
    # data -------------------------------------------------------------------------------------
    categories   = ["metal_nut"],      # add "screw", "cable", "leather" for all four (about 4x the time)
    image_size   = 256,                # resize to 256 x 256 ...
    crop_size    = 224,                # ... then centre-crop 224 x 224 (standard PatchCore / PaDiM protocol)
    # splits (Section 4) -------------------------------------------------------------------------
    split_seed   = 0,
    frac_fit     = 0.70,               # official train normals -> fit the detector
    frac_calfit  = 0.15,               # official train normals -> fit the calibrator (label 0)
    frac_calthr  = 0.15,               # official train normals -> choose the threshold only
    pool_size    = 25,                 # defective images moved OUT of the test set into a calibration pool
    # models (Sections 6-7) ------------------------------------------------------------------------
    patchcore    = dict(layers=["layer2", "layer3"], coreset_ratio=0.10, proj_dim=128, num_neighbors=9, blur_sigma=4),
    padim        = dict(layers=["layer1", "layer2", "layer3"], reduced_dim=550, cov_eps=0.01, blur_sigma=4),
    # extension (Sections 10-12) -------------------------------------------------------------------
    ks           = [5, 10, 20],        # number of labeled defects given to the calibrator
    draws        = 5,                  # 5 random draws of the k defects (seeds 0..4)
    C            = 1.0,                # L2 strength of the logistic calibrator (fixed a priori)
    alpha        = 0.10,               # target false-positive rate (10 %)
    shifts       = ["none", "lighting", "viewpoint"],
    batch_size   = 16,
)
# published image AUROC (%) of PatchCore-10% (Roth et al., CVPR 2022, Table S-per-class) on our categories
PUBLISHED = {"patchcore": dict(metal_nut=100.0, screw=97.0, cable=99.4, leather=100.0),
             "fastflow":  dict(metal_nut=100.0, screw=97.8, cable=100.0, leather=100.0)}
print(json.dumps({k: v for k, v in CFG.items()}, indent=1))
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 2. The data: MVTec AD, used as *proxies* for automotive part types

MVTec AD is an industrial inspection benchmark. It is **not** automotive data, so we use four of its categories as
**proxies** for automotive part types and say so everywhere. The other 11 categories are not used.

| MVTec category | stands in for | why it is a fair proxy |
|---|---|---|
| `metal_nut` | wheel / body fasteners | machined metal; bent, flipped, scratched, colour defects |
| `screw` | threaded fasteners | thread and head damage, random orientation |
| `cable` | wire harness | missing / swapped wires, cut insulation |
| `leather` | interior trim (seats, steering wheel) | colour, cut, fold, glue, poke |

Each category has a `train/good` folder (defect-free only), a `test/<defect type>` folder per defect type plus
`test/good`, and pixel-level `ground_truth` masks for every defective test image.

**Getting the data in Colab.** The cell below tries, in order: (a) a folder that already exists,
(b) Kaggle via `kagglehub` (add your Kaggle token as Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`, or upload
`kaggle.json`), (c) an uploaded `<category>.tar.xz` from the official MVTec site.
""")
code(r"""
DATA_ROOT = Path(os.environ.get("MVTEC_ROOT", "data/mvtec_anomaly_detection"))
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

def find_category(root, cat):
    # the folder that has train/good and test/ for this category, wherever the archive put it
    for p in Path(root).rglob(cat):
        if p.is_dir() and (p / "train" / "good").is_dir() and (p / "test").is_dir():
            return p
    return None

def get_data(categories):
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    missing = [c for c in categories if find_category(DATA_ROOT, c) is None]
    for c in list(missing):                                   # (c) uploaded tar files next to the notebook
        for arch in list(Path(".").glob(f"{c}.tar*")) + list(Path("/content").glob(f"{c}.tar*")):
            print("extracting", arch); tarfile.open(arch).extractall(DATA_ROOT); missing.remove(c); break
    if missing:                                               # (b) Kaggle mirror of MVTec AD
        try:
            try:
                from google.colab import userdata
                os.environ.setdefault("KAGGLE_USERNAME", userdata.get("KAGGLE_USERNAME"))
                os.environ.setdefault("KAGGLE_KEY", userdata.get("KAGGLE_KEY"))
            except Exception:
                pass
            import kagglehub
            kroot = Path(kagglehub.dataset_download("ipythonx/mvtec-ad"))
            for c in missing:
                src = find_category(kroot, c)
                if src is None:                               # some mirrors ship one archive per category
                    arch = next(iter(kroot.rglob(f"{c}.tar*")), None)
                    if arch: tarfile.open(arch).extractall(DATA_ROOT); continue
                else:
                    (DATA_ROOT / c).unlink(missing_ok=True); os.symlink(src.resolve(), DATA_ROOT / c)
        except Exception as e:
            print("Kaggle download failed:", e)
    roots = {c: find_category(DATA_ROOT, c) for c in categories}
    bad = [c for c, p in roots.items() if p is None]
    assert not bad, f"No data for {bad}. Upload {bad[0]}.tar.xz (MVTec AD) to /content and re-run this cell."
    return roots

ROOTS = get_data(CFG["categories"])
for c, p in ROOTS.items():
    print(f"{c:10s} -> {p}")
""")

md(r"""
### 2.1 List every image and its label
`label = 0` means defect-free, `label = 1` means defective. For defective images we also keep the defect type and the
path of its ground-truth mask.
""")
code(r"""
def list_category(cat):
    base = ROOTS[cat]
    train = [dict(path=str(p), label=0, defect_type="good", mask=None)
             for p in sorted((base / "train" / "good").iterdir()) if p.suffix.lower() in IMG_EXT]
    test = []
    for d in sorted((base / "test").iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            if d.name == "good":
                test.append(dict(path=str(p), label=0, defect_type="good", mask=None))
            else:
                m = base / "ground_truth" / d.name / f"{p.stem}_mask.png"
                test.append(dict(path=str(p), label=1, defect_type=d.name, mask=str(m) if m.exists() else None))
    return train, test

RAW = {c: list_category(c) for c in CFG["categories"]}
rows = []
for c, (train, test) in RAW.items():
    rows.append(dict(category=c, split="train", defect_type="good", n=len(train)))
    for t, n in sorted(Counter(r["defect_type"] for r in test).items()):
        rows.append(dict(category=c, split="test", defect_type=t, n=n))
counts = pd.DataFrame(rows)
display(counts.pivot_table(index=["category", "split", "defect_type"], values="n", aggfunc="sum"))
""")

md("### 2.2 What the images look like (one normal part, then one example of every defect type, with its mask)")
code(r"""
for c, (train, test) in RAW.items():
    types = sorted({r["defect_type"] for r in test if r["label"] == 1})
    ex = [train[0]] + [next(r for r in test if r["defect_type"] == t) for t in types]
    fig, ax = plt.subplots(2, len(ex), figsize=(2.1 * len(ex), 4.4))
    for j, r in enumerate(ex):
        ax[0, j].imshow(Image.open(r["path"]).convert("RGB")); ax[0, j].set_title(r["defect_type"], fontsize=9)
        m = np.array(Image.open(r["mask"])) if r["mask"] else np.zeros((10, 10))
        ax[1, j].imshow(m, cmap="gray", vmin=0, vmax=255); ax[1, j].set_title("mask", fontsize=8)
        for a in ax[:, j]: a.axis("off")
    fig.suptitle(f"{c}: top = image, bottom = ground-truth defect mask (white = defect)"); plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 3. Preprocessing
The pretrained backbone expects ImageNet-style input, so every image goes through the same three steps:

1. **Resize** to 256 × 256 (bilinear; masks use nearest-neighbour so they stay binary),
2. **Centre-crop** to 224 × 224,
3. **Normalise** each colour channel with the ImageNet mean and standard deviation.

Test-time *shifts* (Section 12) are applied between step 2 and step 3, i.e. on the real [0, 1] image.
""")
code(r"""
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
img_tf  = T.Compose([T.Resize((CFG["image_size"],) * 2, interpolation=T.InterpolationMode.BILINEAR),
                     T.CenterCrop(CFG["crop_size"]), T.ToTensor()])
mask_tf = T.Compose([T.Resize((CFG["image_size"],) * 2, interpolation=T.InterpolationMode.NEAREST),
                     T.CenterCrop(CFG["crop_size"]), T.ToTensor()])
normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

r = next(r for r in RAW[CFG["categories"][0]][1] if r["label"] == 1)
pil = Image.open(r["path"]).convert("RGB")
x01 = img_tf(pil); xn = normalize(x01)
print("original image size :", pil.size)
print("after resize + crop :", tuple(x01.shape), f"values in [{x01.min():.2f}, {x01.max():.2f}]")
print("after normalisation :", tuple(xn.shape), f"per-channel mean {xn.mean((1, 2)).numpy().round(2)}")
fig, ax = plt.subplots(1, 3, figsize=(9, 3))
ax[0].imshow(pil); ax[0].set_title(f"original {pil.size[0]}x{pil.size[1]}")
ax[1].imshow(x01.permute(1, 2, 0)); ax[1].set_title("resized + cropped 224x224")
ax[2].imshow((xn - xn.min()).div(xn.max() - xn.min()).permute(1, 2, 0)); ax[2].set_title("normalised (rescaled to view)")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
The dataset class returns `(normalised image, mask, label, index)`. The optional `shift` is a function that changes
the image (and moves the mask with it) to simulate a different factory camera; it is used on the **test set only**.
""")
code(r"""
class Shift:
    # Deterministic test-time shift. Parameters are drawn per image from a seeded generator, so both models
    # see exactly the same shifted test images.
    #   lighting : brightness x U(0.6,1.4), contrast x U(0.6,1.4), gamma U(0.7,1.5)      (mask unchanged)
    #   viewpoint: rotation U(+-15 deg), translation U(+-5 %), scale U(0.9,1.1)           (same warp on the mask)
    def __init__(self, kind, seed=123):
        assert kind in ("none", "lighting", "viewpoint")
        self.kind, self.seed = kind, seed

    def __call__(self, img, mask, idx):
        if self.kind == "none":
            return img, mask
        rng = random.Random(f"{self.seed}-{self.kind}-{idx}")
        if self.kind == "lighting":
            img = TF.adjust_brightness(img, rng.uniform(0.6, 1.4))
            img = TF.adjust_contrast(img, rng.uniform(0.6, 1.4))
            img = TF.adjust_gamma(img.clamp(0, 1), rng.uniform(0.7, 1.5))
            return img.clamp(0, 1), mask
        H = img.shape[-1]
        ang = rng.uniform(-15, 15)
        tx, ty = int(rng.uniform(-.05, .05) * H), int(rng.uniform(-.05, .05) * H)
        sc = rng.uniform(0.9, 1.1)
        p = H // 4   # reflect-pad first so rotated corners are not black wedges (that would be a fake defect)
        img = F.pad(img[None], (p, p, p, p), mode="reflect")[0]
        mask = F.pad(mask[None], (p, p, p, p), mode="constant")[0]
        img = TF.affine(img, ang, [tx, ty], sc, [0.0], interpolation=T.InterpolationMode.BILINEAR)
        mask = TF.affine(mask, ang, [tx, ty], sc, [0.0], interpolation=T.InterpolationMode.NEAREST)
        return img[:, p:p + H, p:p + H], mask[:, p:p + H, p:p + H]


class InspectionDataset(torch.utils.data.Dataset):
    def __init__(self, records, shift="none"):
        self.records, self.shift, self.crop = records, Shift(shift), CFG["crop_size"]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = img_tf(Image.open(r["path"]).convert("RGB"))
        mask = ((mask_tf(Image.open(r["mask"]).convert("L")) > 0.5).float() if r.get("mask")
                else torch.zeros(1, self.crop, self.crop))
        img, mask = self.shift(img, mask, i)
        return normalize(img), mask, r["label"], i


def make_loader(records, shift="none"):
    return torch.utils.data.DataLoader(InspectionDataset(records, shift), batch_size=CFG["batch_size"],
                                       shuffle=False, num_workers=2)

# what the two shifts do to the same test image
recs = [r for r in RAW[CFG["categories"][0]][1] if r["label"] == 1][:3]
fig, ax = plt.subplots(len(recs), 3, figsize=(7, 2.4 * len(recs)))
for i, r in enumerate(recs):
    for j, s in enumerate(CFG["shifts"]):
        img, _, _, _ = InspectionDataset([r], s)[0]
        ax[i, j].imshow((img * torch.tensor(IMAGENET_STD)[:, None, None] + torch.tensor(IMAGENET_MEAN)[:, None, None])
                        .clamp(0, 1).permute(1, 2, 0)); ax[i, j].axis("off")
        if i == 0: ax[i, j].set_title(f"shift = {s}")
plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 4. Leakage-free splits (no defective **test** image is ever used for calibration)

The instructor pointed out that using test defects for calibration would leak information. So before any experiment
we split the data into five roles, and **each image has exactly one role**:

| role | taken from | used for |
|---|---|---|
| `normal_fit` (70 %) | official train normals | fitting the detector (PatchCore memory bank / PaDiM Gaussians) |
| `normal_calfit` (15 %) | official train normals | fitting the calibrator (label 0) and z-score statistics |
| `normal_calthr` (15 %) | official train normals | **choosing the threshold only** |
| `defect_pool` (25 images) | official test defects, stratified by defect type | the k labeled defects for the calibrator |
| `test` | the rest of the official test set | **evaluation only** |

The pool is removed from the test set **once**, so every method, every k and every draw is evaluated on the identical
test images. The split uses a fixed seed, so it is the same split our full run used.
""")
code(r"""
def make_split(cat):
    rng = random.Random(f"{CFG['split_seed']}-{cat}")
    train, test = RAW[cat]
    normals = train[:]; rng.shuffle(normals)
    n = len(normals)
    n_fit, n_cal = int(round(CFG["frac_fit"] * n)), int(round(CFG["frac_calfit"] * n))
    split = dict(normal_fit=normals[:n_fit], normal_calfit=normals[n_fit:n_fit + n_cal],
                 normal_calthr=normals[n_fit + n_cal:])
    # defect pool: round-robin over defect types so every type is represented
    by_type = defaultdict(list)
    for r in test:
        if r["label"] == 1: by_type[r["defect_type"]].append(r)
    for t in by_type: rng.shuffle(by_type[t])
    pool, types = [], sorted(by_type)
    while len(pool) < CFG["pool_size"] and any(by_type[t] for t in types):
        for t in types:
            if by_type[t] and len(pool) < CFG["pool_size"]:
                pool.append(by_type[t].pop())
    pool_paths = {r["path"] for r in pool}
    split["defect_pool"] = pool
    split["test"] = [r for r in test if r["path"] not in pool_paths]
    check_isolation(split)
    return split

def check_isolation(split):
    # hard assertion: an image may appear in only one role
    seen = {}
    for role in ["normal_fit", "normal_calfit", "normal_calthr", "defect_pool", "test"]:
        for r in split[role]:
            assert r["path"] not in seen, f"LEAK: {r['path']} in {seen[r['path']]} and {role}"
            seen[r["path"]] = role
    assert all(r["label"] == 1 for r in split["defect_pool"])
    assert all(r["label"] == 0 for role in ["normal_fit", "normal_calfit", "normal_calthr"] for r in split[role])

SPLITS = {c: make_split(c) for c in CFG["categories"]}
print("isolation check passed: no image is used in two roles\n")
tab = pd.DataFrame({c: {"normal_fit": len(s["normal_fit"]), "normal_calfit": len(s["normal_calfit"]),
                        "normal_calthr": len(s["normal_calthr"]), "defect_pool": len(s["defect_pool"]),
                        "test normal": sum(r["label"] == 0 for r in s["test"]),
                        "test defective": sum(r["label"] == 1 for r in s["test"])} for c, s in SPLITS.items()})
display(tab)
for c, s in SPLITS.items():
    print(c, "pool by defect type:", dict(Counter(r["defect_type"] for r in s["defect_pool"])))
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 5. The frozen backbone: Wide-ResNet-50-2 pretrained on ImageNet

Both detectors use the **same** frozen CNN as a feature extractor. We never train it. We cut it after `layer3`
and return the intermediate feature maps. Each spatial position of a feature map describes one small patch of the
image, so a feature map is a grid of "patch descriptors".
""")
code(r"""
class FeatureExtractor(nn.Module):
    def __init__(self, layers):
        super().__init__()
        net = tvm.wide_resnet50_2(weights=tvm.Wide_ResNet50_2_Weights.IMAGENET1K_V1, progress=False)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.layers = list(layers)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)                   # frozen: no gradient, no training

    @torch.no_grad()
    def forward(self, x):
        out, x = {}, self.stem(x)
        for name in ("layer1", "layer2", "layer3"):
            x = getattr(self, name)(x)
            if name in self.layers: out[name] = x
            if name == self.layers[-1]: break
        return out

BACKBONE = FeatureExtractor(["layer1", "layer2", "layer3"]).to(DEVICE)
feats = BACKBONE(xn[None].to(DEVICE))
for k, v in feats.items():
    print(f"{k}: {tuple(v.shape)}  -> {v.shape[2]}x{v.shape[3]} grid of {v.shape[1]}-dim patch descriptors "
          f"(each cell covers about {CFG['crop_size'] // v.shape[2]}x{CFG['crop_size'] // v.shape[2]} pixels)")
fig, ax = plt.subplots(1, 4, figsize=(10, 2.6))
ax[0].imshow(x01.permute(1, 2, 0)); ax[0].set_title("input")
for a, (k, v) in zip(ax[1:], feats.items()):
    a.imshow(v[0].mean(0).cpu(), cmap="viridis"); a.set_title(f"{k} (mean of channels)")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
Both detectors produce, for a batch of images, an **image score** (one number per image) and an **anomaly map**
(one number per patch). This helper upsamples the map to 224 × 224 and smooths it with a Gaussian (σ = 4), as in the
papers, and also returns the three map statistics the calibrator uses later.
""")
code(r"""
def gaussian_blur(maps, sigma):
    r = int(4 * sigma + 0.5)
    x = torch.arange(-r, r + 1, dtype=maps.dtype, device=maps.device)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    maps = F.conv2d(F.pad(maps, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(maps, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))

def map_stats(maps):
    # [N,H,W] -> [N,3] = [max, mean of top-1 % pixels, mean of top-10 % pixels]
    flat = maps.reshape(len(maps), -1); srt = -np.sort(-flat, axis=1); n = flat.shape[1]
    t1, t10 = max(1, int(0.01 * n)), max(1, int(0.10 * n))
    return np.stack([srt[:, 0], srt[:, :t1].mean(1), srt[:, :t10].mean(1)], 1).astype(np.float64)

@torch.no_grad()
def run_detector(det, records, shift="none"):
    scores, maps, masks, t0 = [], [], [], time.time()
    for x, m, _, _ in make_loader(records, shift):
        s, a = det.score_batch(x.to(DEVICE))
        a = F.interpolate(a, size=(CFG["crop_size"],) * 2, mode="bilinear", align_corners=False)
        a = gaussian_blur(a, det.cfg["blur_sigma"])
        scores.append(s.cpu()); maps.append(a[:, 0].cpu()); masks.append(m[:, 0])
    maps = torch.cat(maps).numpy()
    return dict(scores=torch.cat(scores).numpy().astype(np.float64), maps=maps, masks=torch.cat(masks).numpy(),
                stats=map_stats(maps), labels=np.array([r["label"] for r in records]),
                types=np.array([r["defect_type"] for r in records]),
                ms_per_image=1000 * (time.time() - t0) / len(records))
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 6. Model 1: PatchCore (Roth et al., CVPR 2022)

**Idea:** store patch descriptors of normal images in a *memory bank*. A test patch is anomalous if it is far from
every stored normal patch.

1. Take `layer2` and `layer3` features; average each position with its 3 × 3 neighbours (local context);
   upsample `layer3` to the `layer2` grid (28 × 28) and pool everything to a 1024-dim descriptor per patch.
2. Put the descriptors of all `normal_fit` images into the memory bank.
3. **Coreset**: keep only 10 % of them, chosen greedily so they cover the feature space (k-center greedy, done in
   a random 128-dim projection for speed). This makes search 10 × faster with almost no loss.
4. **Patch score** = distance to the nearest memory-bank entry → the anomaly map.
   **Image score** = the largest patch score, re-weighted by how isolated that memory entry is (paper eq. 7).
""")
code(r"""
class PatchCore:
    name = "patchcore"
    EMBED_DIM = 1024

    def __init__(self):
        self.cfg = CFG["patchcore"]
        self.backbone = FeatureExtractor(self.cfg["layers"]).to(DEVICE)
        self.memory = None

    def embed(self, x):
        feats = self.backbone(x)
        maps, ref = [], None
        for name in self.cfg["layers"]:
            f = F.avg_pool2d(feats[name], 3, stride=1, padding=1)            # step 1: 3x3 local neighbourhood
            if ref is None: ref = f.shape[-2:]
            else: f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
            maps.append(f)
        per_layer = [F.adaptive_avg_pool1d(f.permute(0, 2, 3, 1).reshape(-1, 1, f.shape[1]), self.EMBED_DIM)
                     for f in maps]
        emb = torch.cat(per_layer, 1)                                        # [B*h*w, n_layers, 1024]
        emb = F.adaptive_avg_pool1d(emb.reshape(emb.shape[0], -1).unsqueeze(1), self.EMBED_DIM).squeeze(1)
        return emb, ref                                                      # [B*h*w, 1024]

    @torch.no_grad()
    def fit(self, records):
        bank = []
        for x, _, _, _ in make_loader(records):
            e, self.hw = self.embed(x.to(DEVICE)); bank.append(e.cpu())
        bank = torch.cat(bank)                                               # step 2: full memory bank
        self.full_bank_size = len(bank)
        idx = greedy_coreset(bank, self.cfg["coreset_ratio"], self.cfg["proj_dim"])   # step 3
        self.memory = bank[idx].to(DEVICE)
        return self

    @torch.no_grad()
    def score_batch(self, x):
        e, (h, w) = self.embed(x)
        dist, nn_idx = nearest(e, self.memory)                               # step 4: nearest normal patch
        patch = dist.view(x.shape[0], h * w)
        s_star, arg = patch.max(1)                                           # most anomalous patch per image
        m_star = self.memory[nn_idx.view(x.shape[0], h * w)[torch.arange(x.shape[0]), arg]]
        b = min(self.cfg["num_neighbors"], len(self.memory))
        _, nb_i = torch.cdist(m_star, self.memory).topk(b, largest=False)
        test_f = e.view(x.shape[0], h * w, -1)[torch.arange(x.shape[0]), arg]
        d_nb = torch.linalg.norm(self.memory[nb_i] - test_f[:, None], dim=-1)
        weight = 1 - torch.softmax(d_nb, dim=1)[:, 0]                        # eq. 7 re-weighting
        return weight * s_star, patch.view(x.shape[0], 1, h, w)


def nearest(q, bank, chunk=4096):
    d_all, i_all = [], []
    for s in range(0, len(q), chunk):
        d = torch.cdist(q[s:s + chunk], bank); dv, di = d.min(1); d_all.append(dv); i_all.append(di)
    return torch.cat(d_all), torch.cat(i_all)


@torch.no_grad()
def greedy_coreset(features, ratio, proj_dim, seed=0):
    # k-center greedy: repeatedly add the point that is farthest from everything selected so far
    n = len(features); k = max(1, int(n * ratio))
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(features.shape[1], proj_dim, generator=g) / np.sqrt(proj_dim)
    z = (features @ proj).to(DEVICE)
    sel = [int(torch.randint(n, (1,), generator=g))]
    min_d = torch.linalg.norm(z - z[sel[0]], dim=1)
    for _ in range(k - 1):
        nxt = int(torch.argmax(min_d)); sel.append(nxt)
        min_d = torch.minimum(min_d, torch.linalg.norm(z - z[nxt], dim=1))
    return torch.tensor(sel)
""")

md(r"""
## 7. Model 2: PaDiM (Defard et al., ICPR 2021)

**Idea:** for every patch *position* (56 × 56 grid), fit a multivariate Gaussian to the descriptors of the normal
images at that position. A test patch is anomalous if it is unlikely under its position's Gaussian.

1. Concatenate `layer1`, `layer2`, `layer3` features at the `layer1` resolution (1792 channels), keep a fixed random
   subset of 550 channels (the paper's setting for WRN-50).
2. For each position *p*: mean μₚ and covariance Σₚ (+ 0.01·I for stability) over the `normal_fit` images.
3. **Patch score** = Mahalanobis distance √((x−μₚ)ᵀ Σₚ⁻¹ (x−μₚ)). **Image score** = maximum of the map.

Difference to PatchCore: PaDiM assumes each position looks roughly the same in every image (aligned parts), and
models it with one Gaussian; PatchCore makes no alignment assumption and compares with *any* stored normal patch.
""")
code(r"""
class PaDiM:
    name = "padim"

    def __init__(self):
        self.cfg = CFG["padim"]
        self.backbone = FeatureExtractor(self.cfg["layers"]).to(DEVICE)
        self.idx = None

    def embed(self, x):
        feats = self.backbone(x)
        maps, ref = [], None
        for name in self.cfg["layers"]:
            f = feats[name]
            if ref is None: ref = f.shape[-2:]
            else: f = F.interpolate(f, size=ref, mode="nearest")
            maps.append(f)
        emb = torch.cat(maps, 1)                                             # [B, 1792, 56, 56]
        if self.idx is None:                                                 # fixed random 550 channels
            g = torch.Generator().manual_seed(0)
            self.idx = torch.randperm(emb.shape[1], generator=g)[:self.cfg["reduced_dim"]].to(emb.device)
        return emb.index_select(1, self.idx)

    @torch.no_grad()
    def fit(self, records):
        embs = torch.cat([self.embed(x.to(DEVICE)).cpu() for x, _, _, _ in make_loader(records)])
        N, C, H, W = embs.shape
        e = embs.permute(2, 3, 0, 1).reshape(H * W, N, C)                    # one sample set per position
        mean = e.mean(1)
        inv = torch.empty(H * W, C, C)
        eye = self.cfg["cov_eps"] * torch.eye(C, dtype=torch.float64)
        for s in range(0, H * W, 128):                                       # chunked to save memory
            xc = (e[s:s + 128] - mean[s:s + 128, None]).double()
            inv[s:s + 128] = torch.linalg.inv(xc.transpose(1, 2) @ xc / max(N - 1, 1) + eye).float()
        self.mean, self.inv_cov, self.hw = mean.to(DEVICE), inv.to(DEVICE), (H, W)
        return self

    @torch.no_grad()
    def score_batch(self, x):
        e = self.embed(x); B, C, H, W = e.shape
        d = e.permute(2, 3, 0, 1).reshape(H * W, B, C) - self.mean[:, None]
        m = torch.einsum("pbc,pcd,pbd->pb", d, self.inv_cov, d).clamp_min(0).sqrt()   # Mahalanobis
        maps = m.T.reshape(B, 1, H, W)
        return maps.flatten(1).max(1).values, maps
""")

md(r"""
### 6–7. Fit both detectors on `normal_fit` only, then run them once on every other split
Defects never touch the detectors. Each detector is run once on `normal_calfit`, `normal_calthr`, `defect_pool` and on
the test set under each of the three shifts; everything after this point re-uses these outputs.
""")
code(r"""
OUT, COST = {}, []
for c in CFG["categories"]:
    sp = SPLITS[c]
    for Model in (PatchCore, PaDiM):
        t0 = time.time(); det = Model().fit(sp["normal_fit"]); fit_s = time.time() - t0
        if det.name == "patchcore":
            print(f"[{c}] PatchCore: memory bank {det.full_bank_size:,} patches -> coreset {len(det.memory):,} "
                  f"({100 * len(det.memory) / det.full_bank_size:.0f} %), each {det.memory.shape[1]}-dim, fit {fit_s:.1f}s")
        else:
            print(f"[{c}] PaDiM: {det.hw[0]}x{det.hw[1]} = {det.hw[0] * det.hw[1]:,} Gaussians, each {len(det.idx)}-dim "
                  f"(inverse covariance tensor {tuple(det.inv_cov.shape)}), fit {fit_s:.1f}s")
        o = {name: run_detector(det, sp[name]) for name in ("normal_calfit", "normal_calthr", "defect_pool")}
        for sh in CFG["shifts"]:
            o[f"test_{sh}"] = run_detector(det, sp["test"], sh)
        OUT[(det.name, c)] = o
        COST.append(dict(method=det.name, category=c, fit_seconds=fit_s, ms_per_image=o["test_none"]["ms_per_image"]))
        del det; torch.cuda.empty_cache() if DEVICE == "cuda" else None
display(pd.DataFrame(COST).round(1))
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 8. Anomaly maps: what each model "sees"
Each row is one test image. Columns: the image, the ground-truth mask, PatchCore's map and PaDiM's map
(red = more anomalous). A good map lights up where the mask is white and stays dark on normal parts.
""")
code(r"""
def show_maps(c, n_defect=4, n_normal=1, shift="none"):
    recs = SPLITS[c]["test"]
    dtypes = sorted({r["defect_type"] for r in recs if r["label"] == 1})
    pick = [next(i for i, r in enumerate(recs) if r["defect_type"] == t) for t in dtypes[:n_defect]]
    pick += [i for i, r in enumerate(recs) if r["label"] == 0][:n_normal]
    fig, ax = plt.subplots(len(pick), 4, figsize=(9, 2.3 * len(pick)))
    for row, i in enumerate(pick):
        img, _, _, _ = InspectionDataset([recs[i]], shift)[0]
        img = (img * torch.tensor(IMAGENET_STD)[:, None, None] + torch.tensor(IMAGENET_MEAN)[:, None, None]).clamp(0, 1)
        ax[row, 0].imshow(img.permute(1, 2, 0)); ax[row, 0].set_ylabel(recs[i]["defect_type"])
        ax[row, 1].imshow(OUT[("patchcore", c)][f"test_{shift}"]["masks"][i], cmap="gray")
        for j, m in ((2, "patchcore"), (3, "padim")):
            o = OUT[(m, c)][f"test_{shift}"]
            ax[row, j].imshow(img.permute(1, 2, 0)); ax[row, j].imshow(o["maps"][i], cmap="jet", alpha=0.45)
            ax[row, j].set_xlabel(f"image score {o['scores'][i]:.2f}", fontsize=8)
        for j, t in enumerate(["image", "ground truth", "PatchCore map", "PaDiM map"]):
            if row == 0: ax[row, j].set_title(t)
        for a in ax[row]: a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.show()

for c in CFG["categories"]:
    show_maps(c)
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 9. Comparing the two models

**Metrics** (all written out below, nothing imported except `roc_auc_score`):
* **Image AUROC** – can the image score rank defective images above normal ones? Threshold-free, 1.0 = perfect.
  This is the number the papers report, so we use it to check our re-implementation against them.
* **Pixel AUROC** – the same for every pixel of the map against the ground-truth mask (localisation).
* **PRO** (per-region overlap) – average fraction of each defect region that is covered, integrated up to 30 %
  pixel false-positive rate. Unlike pixel AUROC it does not let one large defect dominate small ones.
* **Recall at FPR 10 %** and **realised FPR** – the operating-point metrics of our extension (Sections 11–12).
""")
code(r"""
def image_auroc(labels, scores):
    return float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else float("nan")

def pixel_auroc(masks, maps, max_pixels=4_000_000, seed=0):
    m, a = masks.reshape(-1), maps.reshape(-1)
    if m.size > max_pixels:
        idx = np.random.default_rng(seed).choice(m.size, max_pixels, replace=False); m, a = m[idx], a[idx]
    return float(roc_auc_score(m > 0.5, a))

def pro_score(masks, maps, fpr_limit=0.3, num_th=200):
    masks = masks > 0.5
    regions = [(i, lab == r) for i, mk in enumerate(masks) for lab, n in [ndimage.label(mk)] for r in range(1, n + 1)]
    neg = ~masks; neg_total = neg.sum()
    fprs, pros = [], []
    for t in np.linspace(maps.max(), maps.min(), num_th):
        b = maps > t
        fprs.append((b & neg).sum() / neg_total)
        pros.append(np.mean([(b[i] & reg).sum() / reg.sum() for i, reg in regions]))
        if fprs[-1] > fpr_limit: break
    fprs, pros = np.array(fprs), np.array(pros)
    if fprs[-1] > fpr_limit:                       # interpolate the last point onto the limit
        pros[-1] = pros[-2] + (pros[-1] - pros[-2]) * (fpr_limit - fprs[-2]) / max(fprs[-1] - fprs[-2], 1e-12)
        fprs[-1] = fpr_limit
    return float(np.trapezoid(pros, fprs) / fpr_limit)

def operating_point(labels, scores, tau):
    labels, pred = np.asarray(labels), np.asarray(scores) > tau
    tp = int((pred & (labels == 1)).sum()); fn = int((~pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum()); tn = int((~pred & (labels == 0)).sum())
    return dict(recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), tp=tp, fn=fn, fp=fp, tn=tn)

rows = []
for (m, c), o in OUT.items():
    t = o["test_none"]
    rows.append(dict(method=m, category=c, image_auroc=100 * image_auroc(t["labels"], t["scores"]),
                     pixel_auroc=100 * pixel_auroc(t["masks"], t["maps"]),
                     pro=100 * pro_score(t["masks"][t["labels"] == 1], t["maps"][t["labels"] == 1]),
                     published_image_auroc=PUBLISHED.get(m, {}).get(c, np.nan)))
live = pd.DataFrame(rows)
live["difference_vs_paper"] = live.image_auroc - live.published_image_auroc
print("Detector quality on the (pool-removed) test set, no shift. All values in %.")
print("Note: PaDiM's paper reports no per-class image AUROC, so there is nothing to compare it with.")
display(live.round(1))
""")

md("### 9.1 ROC curves and score distributions")
code(r"""
for c in CFG["categories"]:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for m in ("patchcore", "padim"):
        t = OUT[(m, c)]["test_none"]
        fpr, tpr, _ = roc_curve(t["labels"], t["scores"])
        ax[0].plot(fpr, tpr, color=COLORS[m], lw=2, label=f"{m} (AUROC {100 * image_auroc(t['labels'], t['scores']):.1f})")
    ax[0].plot([0, 1], [0, 1], color="#999", lw=1, ls=":"); ax[0].axvline(CFG["alpha"], color="#999", lw=1, ls="--")
    ax[0].set(xlabel="false-positive rate", ylabel="recall (true-positive rate)", title=f"{c}: image-level ROC")
    ax[0].legend(loc="lower right", fontsize=8)
    for a, m in zip(ax[1:], ("patchcore", "padim")):
        t = OUT[(m, c)]["test_none"]
        bins = np.linspace(t["scores"].min(), t["scores"].max(), 30)
        a.hist(t["scores"][t["labels"] == 0], bins, color="#52514e", alpha=0.55, label="normal test images")
        a.hist(t["scores"][t["labels"] == 1], bins, color=COLORS[m], alpha=0.75, label="defective test images")
        a.set(title=f"{m}: image score distribution", xlabel="image score", ylabel="count"); a.legend(fontsize=8)
    plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 10. Our extension: the few-shot calibrator

The calibrator **does not change the detector** (no defect goes into the memory bank or the Gaussians). It only
re-scores the anomaly map A(x):

1. **Three map statistics** φ(x) = [max(A), mean of the top 1 % pixels, mean of the top 10 % pixels].
   The detector's native score uses only the max. Small, faint defects raise the *area* of moderately high scores
   more than the single maximum, so the other two statistics carry extra information.
2. **Standardise** with the mean and standard deviation of φ on `normal_calfit`: z(x) = (φ(x) − μ) / σ.
3. **Logistic regression** (L2, C = 1, balanced class weights, all fixed in advance) on `normal_calfit` (y = 0) and
   the **k labeled defects from the pool** (y = 1). The calibrated score is s(x) = w · z(x) + b → 4 parameters.

**Ablation ladder** – to isolate what the labels themselves add:

| mode | labels | score | what it tells us |
|---|---|---|---|
| `native` | k = 0 | the detector's own image score | the baseline (paper method) |
| `fusion` | k = 0 | mean of z(x) | gain from using 3 statistics, *without* labels |
| `fewshot` | k = 5, 10, 20 | logistic score | gain from the labeled defects on top of that |
""")
code(r"""
class Calibrator:
    def __init__(self, mode="fewshot", C=1.0, seed=0):
        assert mode in ("native", "fusion", "fewshot")
        self.mode, self.C, self.seed = mode, C, seed

    def fit(self, stats_normal, stats_defects=None):
        self.mu, self.sd = stats_normal.mean(0), stats_normal.std(0) + 1e-8
        if self.mode == "fewshot":
            X = np.concatenate([self.z(stats_normal), self.z(stats_defects)])
            y = np.r_[np.zeros(len(stats_normal)), np.ones(len(stats_defects))]
            self.lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000,
                                         random_state=self.seed).fit(X, y)
        return self

    def z(self, stats):
        return (stats - self.mu) / self.sd

    def score(self, stats, native_scores=None):
        if self.mode == "native": return np.asarray(native_scores, dtype=np.float64)
        if self.mode == "fusion": return self.z(stats).mean(1)
        return self.lr.decision_function(self.z(stats))

# a worked example: PaDiM on the first category, k = 10 defects, draw 0
c0 = CFG["categories"][0]; o = OUT[("padim", c0)]
order = np.random.default_rng([0, sum(map(ord, c0))]).permutation(len(o["defect_pool"]["stats"]))
cal = Calibrator("fewshot", CFG["C"]).fit(o["normal_calfit"]["stats"], o["defect_pool"]["stats"][order[:10]])
print("z-score mean  mu =", cal.mu.round(3), "\nz-score std   sd =", cal.sd.round(3))
print("learned weights w =", {k: round(float(v), 3) for k, v in zip(["max", "top1_mean", "top10_mean"], cal.lr.coef_[0])},
      " bias b =", round(float(cal.lr.intercept_[0]), 3))

t = o["test_none"]; z = cal.z(t["stats"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, (i, j, xl, yl) in zip(ax, [(0, 1, "z(max)", "z(top-1 % mean)"), (0, 2, "z(max)", "z(top-10 % mean)")]):
    a.scatter(z[t["labels"] == 0, i], z[t["labels"] == 0, j], s=18, c="#52514e", label="normal test", alpha=0.7)
    a.scatter(z[t["labels"] == 1, i], z[t["labels"] == 1, j], s=18, c=COLORS["padim"], label="defective test", alpha=0.7)
    zd = cal.z(o["defect_pool"]["stats"][order[:10]])
    a.scatter(zd[:, i], zd[:, j], s=60, marker="*", c="#6250d6", label="the 10 labeled pool defects")
    a.set(xlabel=xl, ylabel=yl); a.legend(fontsize=8)
fig.suptitle(f"PaDiM / {c0}: the calibrator's input space (each dot = one image)"); plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 11. Fixed false-positive-rate threshold (α = 10 %)

A score is only useful on the line once we pick a threshold τ. We fix the target false-positive rate α = 10 %
**before** looking at the test set and choose τ **only from `normal_calthr`** (held-out normal images that neither the
detector nor the calibrator has seen):

τ = the ⌈(1 − α)(n + 1)⌉-th smallest score among the n `normal_calthr` scores (split-conformal quantile).

For exchangeable normal images this bounds the expected false-positive rate by α. We then report the **realised**
test FPR next to the recall, because if normal test images differ from training normals (or the camera shifts), the
realised FPR can be far above 10 %, and that is a finding in itself.
""")
code(r"""
def fixed_fpr_threshold(normal_scores, alpha):
    s = np.sort(np.asarray(normal_scores, dtype=np.float64)); n = len(s)
    r = math.ceil((1 - alpha) * (n + 1))
    return (float(s[-1]), False) if r > n else (float(s[r - 1]), True)

for m in ("patchcore", "padim"):
    o = OUT[(m, c0)]
    cal0 = Calibrator("native").fit(o["normal_calfit"]["stats"])
    thr = cal0.score(o["normal_calthr"]["stats"], o["normal_calthr"]["scores"])
    tau, ok = fixed_fpr_threshold(thr, CFG["alpha"])
    t = o["test_none"]; op = operating_point(t["labels"], t["scores"], tau)
    print(f"{m:9s} n_calthr={len(thr)}  rank={math.ceil((1 - CFG['alpha']) * (len(thr) + 1))}  tau={tau:.3f}  "
          f"-> test recall {100 * op['recall']:.1f} %, realised FPR {100 * op['fpr']:.1f} %  "
          f"(TP {op['tp']}, FN {op['fn']}, FP {op['fp']}, TN {op['tn']})")
    fig, a = plt.subplots(figsize=(8, 2.6))
    bins = np.linspace(min(thr.min(), t["scores"].min()), t["scores"].max(), 35)
    a.hist(thr, bins, color="#86b6ef", alpha=0.8, label="normal_calthr (used to pick tau)")
    a.hist(t["scores"][t["labels"] == 0], bins, color="#52514e", alpha=0.5, label="normal test")
    a.hist(t["scores"][t["labels"] == 1], bins, color=COLORS[m], alpha=0.6, label="defective test")
    a.axvline(tau, color="#0b0b0b", lw=2, ls="--", label=f"tau = {tau:.2f}")
    a.set(title=f"{m} / {c0}: native score, threshold at alpha = 10 %", xlabel="image score"); a.legend(fontsize=8)
    plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 12. The comparison experiment

For every model × category we now run the full ablation ladder on **the same test images**:

* `native` and `fusion` (k = 0), then `fewshot` with k = 5, 10, 20 labeled defects, each with 5 random draws.
  The draws are *nested*: the k = 5 set is inside the k = 10 set, which is inside the k = 20 set.
* Every time, τ is recomputed from `normal_calthr` only.
* Every setting is evaluated under the three test conditions: no shift, lighting shift, viewpoint shift.

This is exactly the loop of our full experiment, just on the categories chosen in `CFG`.
""")
code(r"""
rows = []
for (m, c), o in OUT.items():
    calfit, calthr, pool = o["normal_calfit"], o["normal_calthr"], o["defect_pool"]
    def evaluate(cal, tau, base):
        for sh in CFG["shifts"]:
            t = o[f"test_{sh}"]; s = cal.score(t["stats"], t["scores"])
            rows.append(dict(base, shift=sh, image_auroc=image_auroc(t["labels"], s),
                             **operating_point(t["labels"], s, tau)))
    for mode in ("native", "fusion"):                                    # k = 0 baselines
        cal = Calibrator(mode, CFG["C"]).fit(calfit["stats"])
        tau, _ = fixed_fpr_threshold(cal.score(calthr["stats"], calthr["scores"]), CFG["alpha"])
        evaluate(cal, tau, dict(method=m, category=c, setting=f"k=0 {mode}", k=0, draw=0))
    for d in range(CFG["draws"]):                                        # k > 0 few-shot calibration
        order = np.random.default_rng([d, sum(map(ord, c))]).permutation(len(pool["stats"]))
        for k in CFG["ks"]:
            cal = Calibrator("fewshot", CFG["C"], seed=d).fit(calfit["stats"], pool["stats"][order[:k]])
            tau, _ = fixed_fpr_threshold(cal.score(calthr["stats"]), CFG["alpha"])
            evaluate(cal, tau, dict(method=m, category=c, setting=f"k={k}", k=k, draw=d))
RES = pd.DataFrame(rows)
print(f"{len(RES)} evaluated settings (method x category x mode/k x draw x shift)")
SET_ORDER = ["k=0 native", "k=0 fusion", "k=5", "k=10", "k=20"]
tbl = (RES.groupby(["method", "shift", "setting"])[["recall", "fpr", "image_auroc"]]
          .agg(["mean", "std"]).mul(100).round(1))
tbl = tbl.reindex(pd.MultiIndex.from_product([["patchcore", "padim"], CFG["shifts"], SET_ORDER]))
print("Recall at the 10 % threshold, realised test FPR and image AUROC (mean and std over the 5 draws, in %):")
display(tbl)
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
xs = np.arange(len(SET_ORDER))
for a, sh in zip(ax, CFG["shifts"]):
    for m in ("patchcore", "padim"):
        g = RES[(RES["method"] == m) & (RES["shift"] == sh)].groupby("setting")["recall"]
        mu, sd = g.mean().reindex(SET_ORDER) * 100, g.std().reindex(SET_ORDER).fillna(0) * 100
        a.errorbar(xs, mu, yerr=sd, color=COLORS[m], lw=2, marker="o", ms=7, capsize=3, label=m)
    a.set_xticks(xs, ["native", "fusion", "k=5", "k=10", "k=20"]); a.set_title(f"shift = {sh}")
    a.set_xlabel("scoring mode (k = labeled defects)")
ax[0].set_ylabel("recall at 10 % target FPR (%)"); ax[0].legend()
fig.suptitle(f"Live run on {', '.join(CFG['categories'])}: does adding labeled defects raise recall?")
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
for a, sh in zip(ax, CFG["shifts"]):
    for m in ("patchcore", "padim"):
        g = RES[(RES["method"] == m) & (RES["shift"] == sh)].groupby("setting")["fpr"].mean().reindex(SET_ORDER) * 100
        a.plot(xs, g, color=COLORS[m], lw=2, marker="o", ms=7, label=m)
    a.axhline(100 * CFG["alpha"], color="#999", ls="--", lw=1, label="target 10 %")
    a.set_xticks(xs, ["native", "fusion", "k=5", "k=10", "k=20"]); a.set_title(f"shift = {sh}")
ax[0].set_ylabel("realised test FPR (%)"); ax[0].legend()
fig.suptitle("...and what does it cost in false alarms? (the threshold was set for 10 %)")
plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------
def embed_csv(name, path, cols=None):
    df = pd.read_csv(path)
    txt = df.to_csv(index=False, float_format="%.4g").strip()
    return f'{name} = pd.read_csv(io.StringIO("""\n{txt}\n"""))'

md(r"""
## 13. Full results of our complete run (all 4 categories, Colab T4, 18 Nov 2026)

The sections above re-run the pipeline live on the categories in `CFG`. Our complete experiment ran the same code on
all four categories, with 5 draws per k and three test conditions. FastFlow (the third model) needs about 40 minutes
of training per category, so it was run only for the reproduction; its few-shot extension did not finish because
Colab's GPU quota ran out, and we report it as *not run*.

The raw numbers are embedded below as CSV text, so this section runs without the dataset or a GPU.
""")
code("import io\n" + "\n".join([
    embed_csv("REPRO", RES / "reproduction.csv"),
    embed_csv("MAIN", RES / "summary_main.csv"),
    embed_csv("PERCAT", PERCAT),
    embed_csv("NOVEL", RES / "summary_novel_type.csv"),
    embed_csv("PIXEL", RES / "summary_pixel.csv"),
    embed_csv("COSTF", RES / "compute_cost.csv"),
]) + "\nSET_ORDER = ['k=0 native', 'k=0 fusion', 'k=5', 'k=10', 'k=20']\ncats = ['metal_nut', 'screw', 'cable', 'leather']\nprint('loaded:', {k: len(v) for k, v in dict(REPRO=REPRO, MAIN=MAIN, PERCAT=PERCAT, NOVEL=NOVEL, PIXEL=PIXEL, COST=COSTF).items()}, 'rows')")

md(r"""
### 13.1 Reproduction: are our implementations correct?
Official MVTec train/test split (what the papers use). Image AUROC in %; *difference* = ours − published.
""")
code(r"""
r = REPRO[["method", "category", "image_auroc", "published_image_auroc", "delta_vs_published", "pixel_auroc", "pro",
           "fit_seconds", "ms_per_image"]].copy()
display(r.round(1))
display(r.groupby("method")[["image_auroc", "published_image_auroc", "pixel_auroc", "pro", "fit_seconds", "ms_per_image"]]
         .mean().round(1).reindex(["patchcore", "padim", "fastflow"]))

cats = ["metal_nut", "screw", "cable", "leather"]
fig, ax = plt.subplots(figsize=(9, 3.6)); w = 0.26
for i, m in enumerate(["patchcore", "padim", "fastflow"]):
    v = REPRO[REPRO.method == m].set_index("category").reindex(cats)
    bars = ax.bar(np.arange(4) + (i - 1) * w, v.image_auroc, w - 0.02, color=COLORS[m], label=m)
    ax.scatter(np.arange(4) + (i - 1) * w, v.published_image_auroc, marker="_", s=250, c="#0b0b0b", zorder=3,
               label="published" if i == 0 else None)
ax.set_xticks(range(4), cats); ax.set_ylim(70, 101); ax.set_ylabel("image AUROC (%)")
ax.set_title("Reproduction: our image AUROC per category (bars) vs the published value (black tick)")
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False); plt.tight_layout(); plt.show()
""")
md(r"""
**Reading:** PatchCore is reproduced within 1.4 points of the paper on every category (mean 99.4 % vs 99.1 %
published). PaDiM reaches 92.7 % on average (the paper only reports a 95.3 % mean over all 15 MVTec classes).
FastFlow is clearly below its paper on screw and cable; the paper's best per-class numbers use a CaiT backbone and
500 epochs, we used WRN-50 and 200 epochs to fit the Colab budget, so this gap is expected and stated.
""")

md(r"""
### 13.2 Extension: recall at a fixed 10 % FPR, averaged over the 4 categories
Mean over categories and the 5 draws (± std over draws).
""")
code(r"""
m2 = MAIN.copy()
for col in ["recall_mean", "recall_std", "fpr_mean", "image_auroc_mean"]:
    m2[col] = m2[col] * 100
m2 = m2.rename(columns={"recall_mean": "recall %", "recall_std": "± std", "fpr_mean": "realised FPR %",
                        "image_auroc_mean": "image AUROC %"})
display(m2[["method", "shift", "setting", "recall %", "± std", "realised FPR %", "image AUROC %"]]
        .set_index(["method", "shift", "setting"]).round(1))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for a, sh in zip(ax, ["none", "lighting", "viewpoint"]):
    for m in ("patchcore", "padim"):
        v = MAIN[(MAIN.method == m) & (MAIN["shift"] == sh)].set_index("setting").reindex(SET_ORDER)
        a.errorbar(range(5), 100 * v.recall_mean, yerr=100 * v.recall_std.fillna(0), color=COLORS[m], lw=2,
                   marker="o", ms=7, capsize=3, label=f"{m} recall")
        a.plot(range(5), 100 * v.fpr_mean, color=COLORS[m], lw=1.5, ls=":", marker="s", ms=5, label=f"{m} realised FPR")
    a.axhline(10, color="#999", lw=1, ls="--")
    a.set_xticks(range(5), ["native", "fusion", "k=5", "k=10", "k=20"]); a.set_title(f"shift = {sh}")
ax[0].set_ylabel("%")
fig.legend(*ax[0].get_legend_handles_labels(), ncol=4, fontsize=8, loc="lower center", frameon=False)
fig.suptitle("Full run, mean of 4 categories: recall (solid) and realised false-positive rate (dotted); target FPR = 10 % (dashed)")
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.show()
""")

md("### 13.3 Per category (no shift): where does the calibrator help?")
code(r"""
pc = PERCAT.copy(); pc[["recall", "fpr", "image_auroc"]] *= 100
wide = pc.pivot_table(index=["method", "category"], columns="setting", values="recall").reindex(columns=SET_ORDER)
print("Recall at 10 % target FPR (%), mean of 5 draws:")
display(wide.round(1))
print("Realised test FPR (%):")
display(pc.pivot_table(index=["method", "category"], columns="setting", values="fpr").reindex(columns=SET_ORDER).round(1))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for a, m in zip(ax, ["patchcore", "padim"]):
    w = wide.loc[m].reindex(cats)
    for i, s in enumerate(SET_ORDER):
        a.bar(np.arange(4) + (i - 2) * 0.16, w[s], 0.15,
              color=["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"][i] if m == "patchcore"
              else ["#fbd3c2", "#f5ac8b", "#ef8a5f", "#eb6834", "#b84d22"][i], label=s)
    a.set_xticks(range(4), cats); a.set_title(m); a.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
ax[0].set_ylabel("recall at 10 % target FPR (%)")
fig.suptitle("Per-category recall, light to dark = native, fusion, k = 5, 10, 20"); plt.tight_layout(); plt.show()
""")

md("### 13.4 Unseen defect types, localisation and compute cost")
code(r"""
nv = NOVEL.copy(); nv[["recall", "fpr"]] *= 100
print("Calibrator fitted WITHOUT defect type T, recall measured on type T only (mean over types, categories, draws):")
display(nv.round(1))
px = PIXEL.copy(); px[["pixel_auroc", "pro"]] *= 100
print("Localisation (independent of k, because the calibrator never changes the map):")
display(px.pivot_table(index="method", columns="shift", values=["pixel_auroc", "pro"]).round(1))
print("Compute cost on a Colab T4 (detector fit on normal_fit, inference per test image):")
display(COSTF.groupby("method")[["fit_seconds", "ms_per_image"]].mean().round(1))
""")

# ------------------------------------------------------------------------------------------------
md(r"""
## 14. Conclusions and limitations

**What the numbers show (full run, 4 categories):**
1. **Model choice.** PatchCore is the strongest detector: image AUROC 99.4 % (reproduction) and 98.6 % recall at the
   10 % threshold. PaDiM is weaker (66.8 % recall), FastFlow fell short of its paper under our compute budget.
2. **Few-shot calibration helps the weaker detector where its errors are.** For PaDiM, k = 5 labeled defects raise
   mean recall from 66.8 % to 75.4 % (+8.6 points) and image AUROC from 90.2 % to 92.5 %. The gain is concentrated on
   cable (49 → 66 %) and screw (26.6 → 41.9 %), the small, low-contrast defects, and there the realised FPR stays
   about the same (7–11 %). The *mean* realised FPR rises (12.4 → 32 %) mostly because of leather (see point 4).
   More labels (k = 10, 20) did **not** help further (on screw recall fell back to 28–30 %), so k = 5 was
   already enough for this 4-parameter calibrator.
3. **It does not help PatchCore**, which is already near the ceiling (98.6 → 98.4 %).
4. **The threshold does not transfer.** τ chosen on training normals gives a realised test FPR of 29.8 % for
   PatchCore (81 % on leather) instead of 10 %, and 97 % under viewpoint shift. Calibration raises it further
   (mean over categories ≈ 32–37 % with fusion or few-shot; on leather every
   test normal is flagged). This is the main practical risk for deployment, and the reason Phase II uses
   a two-level REVIEW / FAIL rule with human review.
5. **Unseen defect types** (H3): PaDiM's gain is smaller for a type never shown to the calibrator (70.2 % vs 75.4 %),
   but still above native (62.8 %).

**Limitations we state openly:** MVTec categories are *proxies*, not automotive parts; test normals are few (22–58
per category), so one false alarm moves the FPR by 2–5 points; FastFlow's extension was not run; shifts are
synthetic. NCAT12-DET (real car surfaces) is used in Phase II only as a qualitative check.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}, "accelerator": "GPU",
               "colab": {"provenance": [], "gpuType": "T4"}}
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
