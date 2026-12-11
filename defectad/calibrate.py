"""Post-hoc few-shot calibration and fixed-FPR thresholding (docs/METHOD.md sections 3-4).

The detector is NEVER modified: no defect enters the memory bank, the Gaussian or the flow.
The calibrator only re-scores the detector's anomaly map:

    phi(x) = [max(A), mean of top-1% pixels of A, mean of top-10% pixels of A]     (A = anomaly map)
    z(x)   = (phi(x) - mu_N) / sd_N        mu_N, sd_N from the normal_calfit images only
    s(x)   = w . z(x) + b                  logistic regression, L2 (C=1), class_weight='balanced'
             fitted on {normal_calfit: y=0} U {k defects drawn from defect_pool: y=1}

Three scoring modes (the ablation ladder):
    native        k = 0   s(x) = detector's own image score            (Phase I baseline)
    fusion        k = 0   s(x) = mean(z(x))                            (multi-statistic, no labels)
    fewshot       k > 0   s(x) = logistic score above                  (our extension)
"""
import math

import numpy as np
from sklearn.linear_model import LogisticRegression

STAT_NAMES = ("max", "top1_mean", "top10_mean")


def map_stats(maps):
    """maps: [N,H,W] -> [N,3]"""
    flat = maps.reshape(len(maps), -1)
    srt = -np.sort(-flat, axis=1)
    n = flat.shape[1]
    t1, t10 = max(1, int(0.01 * n)), max(1, int(0.10 * n))
    return np.stack([srt[:, 0], srt[:, :t1].mean(1), srt[:, :t10].mean(1)], 1).astype(np.float64)


class Calibrator:
    def __init__(self, mode="fewshot", C=1.0, seed=0):
        assert mode in ("native", "fusion", "fewshot")
        self.mode, self.C, self.seed = mode, C, seed
        self.mu = self.sd = self.lr = None

    def fit(self, stats_normal_calfit, stats_defects=None):
        self.mu = stats_normal_calfit.mean(0)
        self.sd = stats_normal_calfit.std(0) + 1e-8
        if self.mode == "fewshot":
            assert stats_defects is not None and len(stats_defects) > 0, "fewshot mode needs k > 0 defects"
            X = np.concatenate([self._z(stats_normal_calfit), self._z(stats_defects)])
            y = np.r_[np.zeros(len(stats_normal_calfit)), np.ones(len(stats_defects))]
            self.lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000,
                                         random_state=self.seed).fit(X, y)
        return self

    def _z(self, stats):
        return (stats - self.mu) / self.sd

    def score(self, stats, native_scores=None):
        if self.mode == "native":
            return np.asarray(native_scores, dtype=np.float64)
        if self.mode == "fusion":
            return self._z(stats).mean(1)
        return self.lr.decision_function(self._z(stats))

    def to_dict(self):
        d = dict(mode=self.mode, C=self.C, mu=self.mu.tolist(), sd=self.sd.tolist())
        if self.lr is not None:
            d.update(coef=self.lr.coef_.tolist(), intercept=self.lr.intercept_.tolist())
        return d

    @classmethod
    def from_dict(cls, d):
        c = cls(d["mode"], d["C"])
        c.mu, c.sd = np.array(d["mu"]), np.array(d["sd"])
        if "coef" in d:
            c.lr = LogisticRegression()
            c.lr.coef_, c.lr.intercept_ = np.array(d["coef"]), np.array(d["intercept"])
            c.lr.classes_ = np.array([0.0, 1.0])
        return c


def fixed_fpr_threshold(normal_scores, alpha):
    """Conformal (split) quantile on held-out NORMAL images only.

    tau = the ceil((1 - alpha)(n + 1))-th smallest score among the n normal_calthr scores.
    An image is flagged defective iff s(x) > tau. For exchangeable normal images this guarantees
    P(false positive) <= alpha. If ceil((1-alpha)(n+1)) > n, the guarantee needs more normals: we
    return the maximum and report the warning flag.
    """
    s = np.sort(np.asarray(normal_scores, dtype=np.float64))
    n = len(s)
    r = math.ceil((1 - alpha) * (n + 1))
    if r > n:
        return float(s[-1]), False
    return float(s[r - 1]), True
