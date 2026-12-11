import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def image_auroc(labels, scores):
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def operating_point(labels, scores, tau):
    labels, pred = np.asarray(labels), np.asarray(scores) > tau
    tp = int((pred & (labels == 1)).sum()); fn = int((~pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum()); tn = int((~pred & (labels == 0)).sum())
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return dict(recall=recall, fpr=fpr, precision=precision, f1=f1, tp=tp, fn=fn, fp=fp, tn=tn)


def pixel_auroc(masks, maps, max_pixels=4_000_000, seed=0):
    m, a = masks.reshape(-1), maps.reshape(-1)
    if m.size > max_pixels:
        idx = np.random.default_rng(seed).choice(m.size, max_pixels, replace=False)
        m, a = m[idx], a[idx]
    if m.min() == m.max():
        return float("nan")
    return float(roc_auc_score(m > 0.5, a))


def pro_score(masks, maps, fpr_limit=0.3, num_th=200):
    """Per-Region Overlap integrated up to FPR=fpr_limit and normalised by fpr_limit
    (Bergmann et al., 'Uninformed Students', CVPR 2020)."""
    masks = masks > 0.5
    if not masks.any():
        return float("nan")
    regions = []  # (image index, boolean region)
    for i, m in enumerate(masks):
        lab, n = ndimage.label(m)
        for r in range(1, n + 1):
            regions.append((i, lab == r))
    neg = ~masks
    neg_total = neg.sum()
    ths = np.linspace(maps.max(), maps.min(), num_th)
    fprs, pros = [], []
    for t in ths:
        b = maps > t
        fpr = (b & neg).sum() / neg_total
        pro = np.mean([(b[i] & r).sum() / r.sum() for i, r in regions])
        fprs.append(fpr); pros.append(pro)
        if fpr > fpr_limit:
            break
    fprs, pros = np.array(fprs), np.array(pros)
    if fprs[-1] > fpr_limit:  # interpolate last point onto the limit
        f0, f1, p0, p1 = fprs[-2], fprs[-1], pros[-2], pros[-1]
        pros[-1] = p0 + (p1 - p0) * (fpr_limit - f0) / max(f1 - f0, 1e-12)
        fprs[-1] = fpr_limit
    return float(np.trapezoid(pros, fprs) / fpr_limit)
