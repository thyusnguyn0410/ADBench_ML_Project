"""Chỉ số đánh giá. Precision@K xử lý điểm hòa theo kỳ vọng để không phụ thuộc thứ tự dòng."""
import math
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def precision_at_k(y, s, k):
    cut = np.partition(s, len(s) - k)[len(s) - k]
    above, tie = s > cut, s == cut
    return float((y[above].sum() + (k - above.sum()) * y[tie].mean()) / k)


def best_f1_threshold(y_val, s_val):
    p, r, t = precision_recall_curve(y_val, s_val)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[np.argmax(f)])


def rate_threshold(scores, rate):
    return float(np.quantile(scores, 1 - rate))


def evaluate(y, s, threshold):
    if not np.isfinite(s).all():
        raise ValueError("Điểm bất thường có NaN/Inf")
    return dict(auc_pr=average_precision_score(y, s), auc_roc=roc_auc_score(y, s),
                r_precision=precision_at_k(y, s, int(y.sum())),
                precision_at_5pct=precision_at_k(y, s, math.ceil(0.05 * len(y))),
                f1=f1_score(y, s >= threshold, zero_division=0))
