"""PaDiM (Defard et al., ICPR 2021) - own PyTorch implementation.

1. Features from layer1-3 of a frozen WRN-50, upsampled to layer1 resolution and concatenated (1792 ch).
2. A fixed random subset of d channels (550 for WRN-50, as in the paper).
3. One multivariate Gaussian per spatial position, fitted on nominal images
   (covariance regularised with eps * I).
4. Patch score = Mahalanobis distance to the Gaussian of its position. Image score = max of the map.
"""
import torch
import torch.nn.functional as F

from .base import Detector


class PaDiM(Detector):
    name = "padim"

    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.idx = self.mean = self.inv_cov = None

    def _embed(self, x):
        feats = self.backbone(x)
        maps, ref = [], None
        for name in self.mcfg["layers"]:
            f = feats[name]
            if ref is None:
                ref = f.shape[-2:]
            else:
                f = F.interpolate(f, size=ref, mode="nearest")
            maps.append(f)
        emb = torch.cat(maps, 1)
        if self.idx is None:
            g = torch.Generator().manual_seed(0)
            d = min(self.mcfg["reduced_dim"], emb.shape[1])
            self.idx = torch.randperm(emb.shape[1], generator=g)[:d].to(emb.device)
        return emb.index_select(1, self.idx)

    @torch.no_grad()
    def fit(self, loader):
        embs = torch.cat([self._embed(x.to(self.device)).cpu() for x, _, _, _ in loader])  # [N,C,H,W]
        N, C, H, W = embs.shape
        e = embs.permute(2, 3, 0, 1).reshape(H * W, N, C)
        mean = e.mean(1)
        inv = torch.empty(H * W, C, C)
        eye = self.mcfg["cov_eps"] * torch.eye(C, dtype=torch.float64)
        for s in range(0, H * W, 128):  # chunked in float64: the full stack would need ~8 GB at 56x56x550
            xc = (e[s:s + 128] - mean[s:s + 128, None]).double()
            cov = xc.transpose(1, 2) @ xc / max(N - 1, 1) + eye
            inv[s:s + 128] = torch.linalg.inv(cov).float()
        self.mean = mean.to(self.device)
        self.inv_cov = inv.to(self.device)
        self.hw = (H, W)
        return self

    @torch.no_grad()
    def _maps(self, x):
        e = self._embed(x)
        B, C, H, W = e.shape
        d = e.permute(2, 3, 0, 1).reshape(H * W, B, C) - self.mean[:, None]
        m = torch.einsum("pbc,pcd,pbd->pb", d, self.inv_cov, d).clamp_min(0).sqrt()
        maps = m.T.reshape(B, 1, H, W)
        return maps.flatten(1).max(1).values, maps

    def state(self):
        return dict(idx=self.idx.cpu(), mean=self.mean.cpu(), inv_cov=self.inv_cov.cpu(), hw=self.hw)

    def load_state(self, s):
        self.idx, self.mean, self.inv_cov = (s[k].to(self.device) for k in ("idx", "mean", "inv_cov"))
        self.hw = s["hw"]
        return self
