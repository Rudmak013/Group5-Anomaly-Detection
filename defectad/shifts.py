"""Deterministic test-time shifts (applied to the un-normalised [0,1] image, mask transformed alongside).

lighting  : brightness x U(b), contrast x U(c), gamma U(g)   - photometric only, mask unchanged
viewpoint : rotation U(+-r deg), translation U(+-t * size), scale U(s)  - same affine on image and mask
Parameters per image are drawn from a generator seeded by (seed, image index), so every method sees the
identical shifted test set.
"""
import random

import torch
import torchvision.transforms.functional as TF


class Shift:
    def __init__(self, kind, cfg_shift):
        assert kind in ("none", "lighting", "viewpoint")
        self.kind, self.c, self.seed = kind, cfg_shift, cfg_shift.get("seed", 123)

    def __call__(self, img, mask, idx):
        if self.kind == "none":
            return img, mask
        rng = random.Random(f"{self.seed}-{self.kind}-{idx}")
        if self.kind == "lighting":
            L = self.c["lighting"]
            img = TF.adjust_brightness(img, rng.uniform(*L["brightness"]))
            img = TF.adjust_contrast(img, rng.uniform(*L["contrast"]))
            img = TF.adjust_gamma(img.clamp(0, 1), rng.uniform(*L["gamma"]))
            return img.clamp(0, 1), mask
        V = self.c["viewpoint"]
        H = img.shape[-1]
        ang = rng.uniform(-V["rotate_deg"], V["rotate_deg"])
        tx = int(rng.uniform(-V["translate_frac"], V["translate_frac"]) * H)
        ty = int(rng.uniform(-V["translate_frac"], V["translate_frac"]) * H)
        sc = rng.uniform(*V["scale"])
        # reflect-pad first so rotated corners are filled with plausible background, not black wedges
        # (black wedges would be an artificial anomaly that every detector flags trivially)
        p = H // 4
        img = torch.nn.functional.pad(img[None], (p, p, p, p), mode="reflect")[0]
        mask = torch.nn.functional.pad(mask[None], (p, p, p, p), mode="constant")[0]
        img = TF.affine(img, ang, [tx, ty], sc, [0.0], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.affine(mask, ang, [tx, ty], sc, [0.0], interpolation=TF.InterpolationMode.NEAREST)
        return img[:, p:p + H, p:p + H], mask[:, p:p + H, p:p + H]


SHIFTS = ("none", "lighting", "viewpoint")
