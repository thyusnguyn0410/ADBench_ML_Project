"""Giải thích mô hình đã lưu (seed=42): đóng góp ECOD, TreeSHAP, ca TP/FP/FN, faithfulness."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import config as C
import models as M
import utils_split as US


def contributions(name, model, X, d):
    """Ma trận đóng góp (n, d gốc) theo hướng tăng điểm bất thường; thêm phần của detector nền."""
    if name == "ecod":
        return model.contributions(X), None
    if name == "iforest":
        import shap  # SHAP của path length: dấu âm = làm tăng điểm bất thường
        return -shap.TreeExplainer(model.detector_).shap_values(X), None
    booster, inp = (model, X) if name == "xgboost" else (
        model.clf_, np.hstack([X, model._generate_new_features(X)]))
    v = booster.get_booster().predict(xgb.DMatrix(inp), pred_contribs=True)[:, :-1]
    base = np.abs(v[:, d:]).sum(1) / np.maximum(np.abs(v).sum(1), 1e-12) if name == "xgbod" else None
    return v[:, :d], base


def top(v, k):
    return [f"f{j}" for j in np.argsort(-v)[:k]]


def main():
    cases, faith = [], []
    for ds in C.XAI_DATASETS:
        data = US.prepare(ds, 42, 0.10)
        X, y = data["X_te"], data["y_te"]
        saved = {n: joblib.load(C.XAI_DIR / f"{n}_{ds}.joblib") for n in C.XAI_MODELS}
        for n, s in saved.items():
            assert np.array_equal(s["test_index"], data["test_index"]), "Phép chia không khớp mô hình đã lưu"
        # Chọn ca theo mô hình xgboost
        s = M.score(saved["xgboost"]["model"], "xgboost", X)
        pred = s >= saved["xgboost"]["threshold"]
        picks = {}
        for kind, mask, best in [("TP", pred & (y == 1), np.argmax), ("FP", pred & (y == 0), np.argmax),
                                 ("FN", ~pred & (y == 1), np.argmin)]:
            idx = np.flatnonzero(mask)
            if len(idx):
                picks[kind] = idx[best(s[idx])]
        # Tầm quan trọng toàn cục: mean|đóng góp| trên tối đa 2000 mẫu Test
        sample = np.random.default_rng(42).choice(len(X), min(2000, len(X)), replace=False)
        for name in C.XAI_MODELS:
            model = saved[name]["model"]
            glob, base = contributions(name, model, X[sample], X.shape[1])
            imp = np.abs(glob).mean(0)
            plt.figure(figsize=(6, 4))
            order = np.argsort(imp)[-10:]
            plt.barh([f"f{j}" for j in order], imp[order])
            plt.title(f"{name} - {ds}")
            plt.tight_layout()
            plt.savefig(C.FIG_DIR / f"xai_{ds}_{name}.png", dpi=300)
            plt.close()
            # Faithfulness: thay dần đặc trưng quan trọng nhất bằng trung bình Train (= 0 sau chuẩn hóa)
            X_ab = X.copy()
            faith.append(dict(dataset=ds, model=name, removed=0,
                              auc_pr=average_precision_score(y, M.score(model, name, X_ab))))
            for k, j in enumerate(np.argsort(-imp)[:5], 1):
                X_ab[:, j] = 0
                faith.append(dict(dataset=ds, model=name, removed=k,
                                  auc_pr=average_precision_score(y, M.score(model, name, X_ab))))
        for kind, i in picks.items():
            vec = {n: contributions(n, saved[n]["model"], X[i:i + 1], X.shape[1]) for n in C.XAI_MODELS}
            row = dict(dataset=ds, case=kind, test_row=int(data["test_index"][i]), y_true=int(y[i]),
                       xgboost_score=s[i], xgbod_base_detector_share=vec["xgbod"][1][0])
            ecod = vec["ecod"][0][0]
            for n in C.XAI_MODELS:
                v = vec[n][0][0]
                row[f"top5_{n}"] = " ".join(top(v, 5))
                if n != "ecod":
                    row[f"spearman_ecod_{n}"] = spearmanr(ecod, v).statistic
                    a, b = set(top(ecod, 3)), set(top(v, 3))
                    row[f"jaccard3_ecod_{n}"] = len(a & b) / len(a | b)
            cases.append(row)
    pd.DataFrame(cases).to_csv(C.CSV_DIR / "xai_cases.csv", index=False)
    pd.DataFrame(faith).to_csv(C.CSV_DIR / "xai_faithfulness.csv", index=False)
    print(pd.DataFrame(cases)[["dataset", "case", "top5_ecod", "top5_xgboost", "jaccard3_ecod_xgboost",
                               "xgbod_base_detector_share"]].to_string())


if __name__ == "__main__":
    main()
