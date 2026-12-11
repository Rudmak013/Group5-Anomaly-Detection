"""PatchCore (Roth et al., CVPR 2022) - own PyTorch implementation.

1. Mid-level features (layer2, layer3) of a frozen WRN-50.
2. Local neighbourhood aggregation: 3x3 average pooling, stride 1 (paper: p=3).
3. layer3 upsampled to layer2 resolution, concatenated, then adaptive-average-pooled per patch to a fixed
   dimension (1024, as in the reference implementation).
4. Memory bank of all nominal patches, reduced by greedy (k-center) coreset selection computed in a random
   128-d projection (paper section 3.2).
5. Patch score = distance to nearest memory-bank element. Image score = max patch score, re-weighted by
   how isolated that memory element is among its b nearest neighbours (paper eq. 7).
"""
import numpy as np
import torch
import torch.nn.functional as F

from .base import Detector

EMBED_DIM = 1024


class PatchCore(Detector):
    name = "patchcore"

    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.memory = None
        self.feat_hw = None

    def _embed(self, x):
        feats = self.backbone(x)
        maps = []
        ref = None
        for name in self.mcfg["layers"]:
            f = F.avg_pool2d(feats[name], 3, stride=1, padding=1)
            if ref is None:
                ref = f.shape[-2:]
            else:
                f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
            maps.append(f)
        # per-layer adaptive pooling to a common dim, then average across layers -> EMBED_DIM
        h, w = ref
        per_layer = []
        for f in maps:
            p = f.permute(0, 2, 3, 1).reshape(-1, 1, f.shape[1])
            per_layer.append(F.adaptive_avg_pool1d(p, EMBED_DIM))
        emb = torch.cat(per_layer, 1)  # [B*h*w, L, D]
        emb = F.adaptive_avg_pool1d(emb.reshape(emb.shape[0], -1).unsqueeze(1), EMBED_DIM).squeeze(1)
        return emb, (h, w)

    @torch.no_grad()
    def fit(self, loader):
        bank = []
        for x, _, _, _ in loader:
            e, self.feat_hw = self._embed(x.to(self.device))
            bank.append(e.cpu())
        bank = torch.cat(bank)
        idx = greedy_coreset(bank, self.mcfg["coreset_ratio"], self.mcfg["coreset_proj_dim"], self.device)
        self.memory = bank[idx].to(self.device)
        return self

    @torch.no_grad()
    def _maps(self, x):
        e, (h, w) = self._embed(x)
        dist, nn_idx = chunked_nn(e, self.memory)
        patch = dist.view(x.shape[0], h * w)
        # image score with re-weighting (eq. 7)
        s_star, arg = patch.max(1)
        m_star = self.memory[nn_idx.view(x.shape[0], h * w)[torch.arange(x.shape[0]), arg]]
        b = min(self.mcfg["num_neighbors"], len(self.memory))
        nb_d, nb_i = torch.cdist(m_star, self.memory).topk(b, largest=False)
        test_f = e.view(x.shape[0], h * w, -1)[torch.arange(x.shape[0]), arg]
        d_to_nb = torch.linalg.norm(self.memory[nb_i] - test_f[:, None], dim=-1)
        weight = 1 - torch.softmax(d_to_nb, dim=1)[:, 0]  # numerically stable form of eq. 7
        scores = weight * s_star
        return scores, patch.view(x.shape[0], 1, h, w)

    def state(self):
        return dict(memory=self.memory.cpu(), feat_hw=self.feat_hw)

    def load_state(self, state):
        self.memory = state["memory"].to(self.device)
        self.feat_hw = state["feat_hw"]
        return self


def chunked_nn(q, bank, chunk=4096):
    d_all, i_all = [], []
    for s in range(0, len(q), chunk):
        d = torch.cdist(q[s:s + chunk], bank)
        dv, di = d.min(1)
        d_all.append(dv)
        i_all.append(di)
    return torch.cat(d_all), torch.cat(i_all)


@torch.no_grad()
def greedy_coreset(features, ratio, proj_dim, device, seed=0):
    """Approximate k-center greedy selection (Sener & Savarese 2018) in a random projection."""
    n = len(features)
    k = max(1, int(n * ratio))
    if k >= n:
        return torch.arange(n)
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(features.shape[1], proj_dim, generator=g) / np.sqrt(proj_dim)
    z = (features @ proj).to(device)
    start = int(torch.randint(n, (1,), generator=g))
    selected = [start]
    min_d = torch.linalg.norm(z - z[start], dim=1)
    for _ in range(k - 1):
        nxt = int(torch.argmax(min_d))
        selected.append(nxt)
        min_d = torch.minimum(min_d, torch.linalg.norm(z - z[nxt], dim=1))
    return torch.tensor(selected)
