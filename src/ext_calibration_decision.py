"""PHẦN MỞ RỘNG (ngoài Quy định chung): calibration và Approve/Review/Reject.
Dùng nhãn ĐẦY ĐỦ của Train (không phải ngân sách ít nhãn); chia Train thành fit/val 80/20.
Calibrator và ngưỡng chỉ học trên val; Test chỉ để báo cáo. Ngưỡng và kịch bản đều là GIẢ ĐỊNH."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, log_loss, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import config as C
import models as M
import utils_metrics as UM
import utils_split as US

MODELS = ("logreg", "rf", "lightgbm", "catboost")


def ece(y, p, bins=15):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in np.unique(b)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def review_threshold(y_val, p_val, target_recall):
    """Ngưỡng cao nhất vẫn đạt recall mục tiêu trên val."""
    pos = np.sort(p_val[y_val == 1])
    return pos[int(np.floor((1 - target_recall) * len(pos)))]


def reject_threshold(y_val, p_val, target_precision):
    """Ngưỡng thấp nhất có precision >= mục tiêu trên val; inf nếu không đạt."""
    order = np.argsort(-p_val, kind="stable")
    p, yy = p_val[order], y_val[order]
    prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    boundary = np.r_[p[1:] != p[:-1], True]  # không cắt giữa các điểm hòa
    ok = np.flatnonzero(boundary & (prec >= target_precision))
    return p[ok[-1]] if len(ok) else np.inf


def predict(name, seed, Xf, yf, Xv, yv, Xt, dataset):
    """Huấn luyện và lưu xác suất để chạy lại được khi bị ngắt."""
    cache = C.RAW_DIR / "ext_cache" / f"{dataset}_{name}_s{seed}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return z["pv"], z["pt"]
    M.set_seed(seed)
    if name == "lightgbm":
        # scale_pos_weight rất lớn làm boosting mất ổn định trên fraud -> chọn theo PR-AUC trên VAL.
        best = None
        for spw in (1.0, np.sqrt((len(yf) - yf.sum()) / yf.sum()), (len(yf) - yf.sum()) / yf.sum()):
            m = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05, min_child_samples=50,
                               scale_pos_weight=spw, random_state=seed, verbose=-1).fit(Xf, yf)
            ap = average_precision_score(yv, m.predict_proba(Xv)[:, 1])
            if best is None or ap > best[0]:
                best = (ap, m, spw)
        model = best[1]
        print(f"lightgbm seed={seed}: scale_pos_weight={best[2]:.1f} (chọn trên val)")
    else:
        model = M.build(name, seed, yf).fit(Xf, yf)
    pv, pt = model.predict_proba(Xv)[:, 1], model.predict_proba(Xt)[:, 1]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, pv=pv, pt=pt)
    return pv, pt


def main(dataset="fraud"):
    X, y = US.load_dataset(dataset)
    cal_rows, dec_rows = [], []
    fig, ax = plt.subplots(figsize=(6, 6))
    for seed in C.SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=C.TEST_SIZE, stratify=y, random_state=seed)
        fit, val = train_test_split(tr, test_size=C.VAL_SIZE, stratify=y[tr], random_state=seed)
        sc = StandardScaler().fit(X[fit])
        Xf, Xv, Xt = (sc.transform(X[i]) for i in (fit, val, te))
        for name in MODELS:
            pv, pt = predict(name, seed, Xf, y[fit], Xv, y[val], Xt, dataset)
            platt = LogisticRegression(C=1e6).fit(logit(pv), y[val])
            iso = IsotonicRegression(out_of_bounds="clip").fit(pv, y[val])
            probs = {"raw": (pv, pt),
                     "platt": (platt.predict_proba(logit(pv))[:, 1], platt.predict_proba(logit(pt))[:, 1]),
                     "isotonic": (iso.predict(pv), iso.predict(pt))}
            for method, (qv, qt) in probs.items():
                thr = UM.best_f1_threshold(y[val], qv)
                tn, fp, fn, tp = confusion_matrix(y[te], qt >= thr).ravel()
                fpr, tpr, _ = roc_curve(y[te], qt)
                k = int(np.ceil(0.01 * len(te)))
                pk = UM.precision_at_k(y[te], qt, k)
                cal_rows.append(dict(model=name, method=method, seed=seed, pr_auc=average_precision_score(y[te], qt),
                                     recall_at_fpr5=tpr[fpr <= 0.05].max(), precision_at_1pct=pk,
                                     recall_at_1pct=pk * k / y[te].sum(), f1=2 * tp / (2 * tp + fp + fn),
                                     tn=tn, fp=fp, fn=fn, tp=tp, brier=brier_score_loss(y[te], qt),
                                     log_loss=log_loss(y[te], np.clip(qt, 1e-6, 1 - 1e-6)), ece=ece(y[te], qt)))
                if seed == C.SEEDS[0] and method != "platt":
                    if not np.isfinite(qt).all():
                        raise ValueError(f"{name}-{method}: qt có NaN/Inf")
                    q_edges = np.unique(np.quantile(qt, np.linspace(0, 1, 1001)))
                    if len(q_edges) <= 20:
                        g = pd.DataFrame(dict(p=qt, y=y[te])).groupby("p", as_index=False)["y"].mean()
                    else:
                        b = np.clip(np.searchsorted(q_edges, qt, side="right") - 1, 0, len(q_edges) - 2)
                        g = pd.DataFrame(dict(p=qt, y=y[te], b=b)).groupby("b", observed=True)[["p", "y"]].mean()
                    ax.plot(g.p, g.y, ".", ms=3, label=f"{name}-{method}")
            # Phân quyết định trên xác suất Platt; phân tích độ nhạy theo mục tiêu giả định
            qv, qt = probs["platt"]
            for rec in (0.80, 0.90, 0.95):
                for prec in (0.80, 0.90, 0.95):
                    lo, hi = review_threshold(y[val], qv, rec), reject_threshold(y[val], qv, prec)
                    hi = max(hi, lo)
                    reject, review = qt >= hi, (qt >= lo) & (qt < hi)
                    approve = ~reject & ~review
                    dec_rows.append(dict(
                        model=name, seed=seed, target_recall=rec, target_precision=prec, t_review=lo, t_reject=hi,
                        n_approve=approve.sum(), n_review=review.sum(), n_reject=reject.sum(),
                        fraud_approved=y[te][approve].sum(), fraud_in_review=y[te][review].sum(),
                        fraud_rejected=y[te][reject].sum(),
                        precision_reject=y[te][reject].mean() if reject.any() else np.nan,
                        recall_flagged=y[te][~approve].sum() / y[te].sum()))
    C.CSV_DIR.mkdir(exist_ok=True)
    cal, dec = pd.DataFrame(cal_rows), pd.DataFrame(dec_rows)
    cal.to_csv(C.CSV_DIR / f"ext_calibration_{dataset}.csv", index=False)
    dec.to_csv(C.CSV_DIR / f"ext_decision_{dataset}.csv", index=False)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="Xác suất dự đoán", ylabel="Tỷ lệ gian lận quan sát", title=f"Calibration - {dataset}, seed 42")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"ext_calibration_{dataset}.png", dpi=300)
    print(cal.groupby(["model", "method"])[["pr_auc", "recall_at_fpr5", "f1", "brier", "log_loss", "ece"]].mean().round(5))
    print(dec[(dec.target_recall == 0.9) & (dec.target_precision == 0.9)].groupby("model")[
        ["n_review", "n_reject", "fraud_approved", "precision_reject", "recall_flagged"]].mean().round(3))


if __name__ == "__main__":
    main()
