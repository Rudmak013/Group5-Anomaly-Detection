import numpy as np
import torch
import torch.nn.functional as F

from ..backbone import FeatureExtractor


def gaussian_blur(maps, sigma):
    """maps: [N,1,H,W] tensor. Separable Gaussian, kernel radius 4*sigma (same as the papers' scipy filter)."""
    if sigma <= 0:
        return maps
    r = int(4 * sigma + 0.5)
    x = torch.arange(-r, r + 1, dtype=maps.dtype, device=maps.device)
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    k = (k / k.sum())
    maps = F.conv2d(F.pad(maps, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    maps = F.conv2d(F.pad(maps, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return maps


class Detector:
    """Common interface. Subclasses implement fit(loader) and _maps(x) -> (image_scores [B], maps [B,1,h,w])."""

    name = "base"

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.mcfg = cfg["methods"][self.name]
        self.device = device
        self.crop = cfg["data"]["crop_size"]
        self.backbone = FeatureExtractor(cfg["backbone"]["name"], self.mcfg["layers"],
                                         cfg["backbone"]["pretrained"]).to(device)

    @torch.no_grad()
    def predict(self, loader):
        """Returns image_scores [N] and anomaly maps [N,H,W] (float32 numpy), at crop resolution."""
        scores, maps = [], []
        for x, _, _, _ in loader:
            s, m = self._maps(x.to(self.device))
            m = F.interpolate(m, size=(self.crop, self.crop), mode="bilinear", align_corners=False)
            m = gaussian_blur(m, self.mcfg.get("blur_sigma", 4))
            scores.append(s.cpu())
            maps.append(m[:, 0].cpu())
        return torch.cat(scores).numpy().astype(np.float32), torch.cat(maps).numpy().astype(np.float32)

    def state(self):
        raise NotImplementedError

    def load_state(self, state):
        raise NotImplementedError
