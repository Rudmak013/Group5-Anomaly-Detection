"""FastFlow (Yu et al., 2021) - own PyTorch implementation of the 2D normalizing flow.

Per backbone stage: LayerNorm -> K affine-coupling steps whose sub-networks are convolutional
(alternating 3x3 and 1x1 kernels, so spatial layout is kept). Each step: split channels in two halves,
predict (log-scale, shift) for one half from the other, then a fixed channel permutation.
Trained by maximum likelihood on nominal features only (backbone frozen).
Anomaly map: -mean over stages of exp(log p(z)) per position, upsampled (as in the official/anomalib code).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Detector


class Subnet(nn.Module):
    def __init__(self, c_in, c_out, hidden, k):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c_in, hidden, k, padding=k // 2), nn.ReLU(),
                                 nn.Conv2d(hidden, c_out, k, padding=k // 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)  # start as identity flow

    def forward(self, x):
        return self.net(x)


class CouplingStep(nn.Module):
    def __init__(self, c, hidden_ratio, k, clamp, seed):
        super().__init__()
        self.c1 = c // 2
        self.c2 = c - self.c1
        self.sub = Subnet(self.c1, 2 * self.c2, max(1, int(c * hidden_ratio)), k)
        self.clamp = clamp
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("perm", torch.randperm(c, generator=g))

    def forward(self, x):
        x1, x2 = x[:, :self.c1], x[:, self.c1:]
        s, t = self.sub(x1).chunk(2, 1)
        s = self.clamp * torch.tanh(s / self.clamp)
        y2 = x2 * torch.exp(s) + t
        y = torch.cat([x1, y2], 1)[:, self.perm]
        return y, s.sum(1)  # log|det J| per position


class Flow2D(nn.Module):
    def __init__(self, c, hw, steps, hidden_ratio, conv3x3_only, clamp, seed):
        super().__init__()
        self.norm = nn.LayerNorm([c, *hw], elementwise_affine=True)
        self.steps = nn.ModuleList([
            CouplingStep(c, hidden_ratio, 3 if (conv3x3_only or i % 2 == 0) else 1, clamp, seed * 100 + i)
            for i in range(steps)])

    def forward(self, f):
        z = self.norm(f)
        logdet = torch.zeros(z.shape[0], *z.shape[-2:], device=z.device)
        for st in self.steps:
            z, ld = st(z)
            logdet = logdet + ld
        return z, logdet


class FastFlow(Detector):
    name = "fastflow"

    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.flows = None

    def _build(self, feats):
        m = self.mcfg
        self.flows = nn.ModuleList([
            Flow2D(f.shape[1], tuple(f.shape[-2:]), m["flow_steps"], m["hidden_ratio"], m["conv3x3_only"],
                   m["clamp"], i) for i, f in enumerate(feats.values())]).to(self.device)

    def fit(self, loader, log=print):
        """The backbone is frozen and there is no augmentation, so its features are computed ONCE and cached.
        Only the flow is trained, on the cached features. (Re-decoding the 1024 px PNGs every epoch made the
        first version take 30-50 min per category on a Colab T4; with the cache it takes a few minutes.)"""
        m = self.mcfg
        with torch.no_grad():
            cache = None
            for x, _, _, _ in loader:
                feats = self.backbone(x.to(self.device))
                if cache is None:
                    cache = {k: [] for k in feats}
                for k, f in feats.items():
                    cache[k].append(f.half())  # fp16 storage halves memory; cast back to fp32 per batch
            cache = {k: torch.cat(v) for k, v in cache.items()}
        n = next(iter(cache.values())).shape[0]
        self._build({k: v[:1].float() for k, v in cache.items()})
        opt = torch.optim.Adam(self.flows.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
        g = torch.Generator().manual_seed(0)
        bs = m.get("batch_size", 32)
        self.loss_curve = []
        for ep in range(m["epochs"]):
            self.flows.train()
            tot, nb = 0.0, 0
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, bs):
                idx = perm[s:s + bs].to(next(iter(cache.values())).device)
                loss = 0.0
                for flow, f in zip(self.flows, (v.index_select(0, idx).float() for v in cache.values())):
                    z, logdet = flow(f)
                    # negative log-likelihood per position (constant dropped)
                    loss = loss + (0.5 * (z ** 2).sum(1) - logdet).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
                nb += 1
            self.loss_curve.append(tot / max(nb, 1))
            if log and (ep % 10 == 0 or ep == m["epochs"] - 1):
                log(f"  fastflow epoch {ep + 1}/{m['epochs']}  nll={self.loss_curve[-1]:.3f}")
        self.flows.eval()
        return self

    @torch.no_grad()
    def _maps(self, x):
        self.flows.eval()
        feats = self.backbone(x)
        size = None
        probs = []
        for flow, f in zip(self.flows, feats.values()):
            z, _ = flow(f)
            log_p = -0.5 * (z ** 2).mean(1, keepdim=True)
            size = size or f.shape[-2:]
            probs.append(F.interpolate(torch.exp(log_p), size=size, mode="bilinear", align_corners=False))
        maps = -torch.stack(probs).mean(0) + 1.0  # >= 0, larger = more anomalous
        return maps.flatten(1).max(1).values, maps

    def state(self):
        return dict(flows=self.flows.state_dict(), shapes=self._shapes, loss_curve=getattr(self, "loss_curve", []))

    @property
    def _shapes(self):
        return [(fl.norm.normalized_shape[0], tuple(fl.norm.normalized_shape[1:])) for fl in self.flows]

    def load_state(self, s):
        m = self.mcfg
        self.flows = nn.ModuleList([
            Flow2D(c, hw, m["flow_steps"], m["hidden_ratio"], m["conv3x3_only"], m["clamp"], i)
            for i, (c, hw) in enumerate(s["shapes"])]).to(self.device)
        self.flows.load_state_dict(s["flows"])
        self.flows.eval()
        return self
