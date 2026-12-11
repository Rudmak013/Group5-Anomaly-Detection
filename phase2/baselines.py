"""Non-learned baseline required by the Phase II brief ("simpler approach"):
pixel-difference rule = blurred absolute difference to the mean defect-free image, image score = max.
This is what a conventional rule-based vision check does: no learned features, one template per part."""
import numpy as np
from PIL import Image
from scipy import ndimage

from defectad.data import image_transform


class PixelRule:
    def __init__(self, cfg, sigma=4):
        self.tf = image_transform(cfg["data"]["image_size"], cfg["data"]["crop_size"])
        self.sigma = sigma

    def _gray(self, path):
        return self.tf(Image.open(path).convert("RGB")).mean(0).numpy()

    def fit(self, records):
        self.template = np.mean([self._gray(r["path"]) for r in records], 0)
        return self

    def score(self, records):
        maps = np.stack([ndimage.gaussian_filter(np.abs(self._gray(r["path"]) - self.template), self.sigma)
                         for r in records])
        return maps.reshape(len(maps), -1).max(1), maps
