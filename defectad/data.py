"""MVTec AD file listing and a minimal Dataset with the PatchCore/PaDiM preprocessing protocol."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def list_category(root, category):
    """Return official train normals and official test records for one MVTec AD category.

    Each record: dict(path, label (0 normal / 1 defect), defect_type, mask (path or None)).
    """
    base = Path(root) / category
    if not base.exists():
        raise FileNotFoundError(f"{base} not found - see data/README.md for the download step")
    train = [
        dict(path=str(p), label=0, defect_type="good", mask=None)
        for p in sorted((base / "train" / "good").iterdir()) if p.suffix.lower() in IMG_EXT
    ]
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
                test.append(dict(path=str(p), label=1, defect_type=d.name,
                                 mask=str(m) if m.exists() else None))
    return train, test


def image_transform(image_size=256, crop_size=224):
    return T.Compose([
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(crop_size),
        T.ToTensor(),
    ])


def mask_transform(image_size=256, crop_size=224):
    return T.Compose([
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.NEAREST),
        T.CenterCrop(crop_size),
        T.ToTensor(),
    ])


normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)


class InspectionDataset(Dataset):
    """Returns (normalized image, mask, label, index). `shift` is an optional callable applied
    to the un-normalized [0,1] image tensor and mask *before* normalization (test-time shift)."""

    def __init__(self, records, image_size=256, crop_size=224, shift=None):
        self.records = records
        self.tf = image_transform(image_size, crop_size)
        self.mtf = mask_transform(image_size, crop_size)
        self.crop = crop_size
        self.shift = shift

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = self.tf(Image.open(r["path"]).convert("RGB"))
        if r.get("mask"):
            mask = (self.mtf(Image.open(r["mask"]).convert("L")) > 0.5).float()
        else:
            mask = torch.zeros(1, self.crop, self.crop)
        if self.shift is not None:
            img, mask = self.shift(img, mask, i)
        return normalize(img), mask, r["label"], i


def make_loader(records, cfg, shift=None, shuffle=False, batch_size=None):
    ds = InspectionDataset(records, cfg["data"]["image_size"], cfg["data"]["crop_size"], shift)
    return DataLoader(ds, batch_size=batch_size or cfg["runtime"]["batch_size"], shuffle=shuffle,
                      num_workers=cfg["runtime"].get("num_workers", 0))


def load_pil_as_tensor(img, cfg):
    """For the Phase II app: PIL image -> (normalized tensor [1,3,H,W], display array HxWx3 uint8)."""
    t = image_transform(cfg["data"]["image_size"], cfg["data"]["crop_size"])(img.convert("RGB"))
    disp = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return normalize(t).unsqueeze(0), disp
