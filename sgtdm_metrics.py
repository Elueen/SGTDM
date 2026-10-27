"""Offline evaluation metrics (Sec. 4.1.6) for binary action probabilities."""
import numpy as np


def binary_stats(y, y_hat):
    y = y.astype(int); y_hat = y_hat.astype(int)
    tp = int(((y == 1) & (y_hat == 1)).sum()); tn = int(((y == 0) & (y_hat == 0)).sum())
    fp = int(((y == 0) & (y_hat == 1)).sum()); fn = int(((y == 1) & (y_hat == 0)).sum())
    n = max(1, tp + tn + fp + fn)
    acc = (tp + tn) / n
    prec1 = tp / max(1, tp + fp); rec1 = tp / max(1, tp + fn)
    f1_1 = 2 * prec1 * rec1 / max(1e-8, prec1 + rec1)
    prec0 = tn / max(1, tn + fn); rec0 = tn / max(1, tn + fp)
    f1_0 = 2 * prec0 * rec0 / max(1e-8, prec0 + rec0)
    return dict(acc=acc, precision=prec1, recall=rec1, f1=f1_1, macro_f1=0.5 * (f1_0 + f1_1),
                balanced_acc=0.5 * (rec0 + rec1), tp=tp, tn=tn, fp=fp, fn=fn)


def pr_auc(y, s):
    y = y.astype(float); order = np.argsort(-s); y = y[order]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    if tp[-1] == 0:
        return 0.0
    precision = tp / np.maximum(tp + fp, 1); recall = tp / tp[-1]
    return float(np.trapz(precision, recall))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    out, n = 0.0, len(p)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(out)


def nll(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def all_metrics(y, p, thr=0.5, prefix=""):
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    valid = (y == 0) | (y == 1)
    y, p = y[valid], p[valid]
    if len(y) == 0:
        return {f"{prefix}n": 0}
    out = {f"{prefix}n": int(len(y)), f"{prefix}pos_rate": float(y.mean())}
    for k, v in binary_stats(y, (p >= thr).astype(int)).items():
        out[f"{prefix}{k}"] = v
    out[f"{prefix}pr_auc"] = pr_auc(y, p)
    out[f"{prefix}brier"] = brier(y, p)
    out[f"{prefix}ece"] = ece(y, p)
    out[f"{prefix}nll"] = nll(y, p)
    out[f"{prefix}mean_p"] = float(p.mean())
    return out
