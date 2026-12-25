"""Bước 1-2: kiểm toán dữ liệu (Bảng 4.1), data dictionary và kiểm tra rò rỉ."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import config as C
import utils_split as US


def main():
    C.CSV_DIR.mkdir(exist_ok=True)
    audit, dictionary = [], []
    for name in C.DATASETS:
        X, y = US.load_dataset(name)
        df = pd.DataFrame(X)
        auc = np.array([roc_auc_score(y, X[:, j]) for j in range(X.shape[1])])
        auc = np.maximum(auc, 1 - auc)  # chỉ để rà soát rò rỉ, KHÔNG dùng chọn đặc trưng
        corr = np.abs(np.corrcoef(X, rowvar=False))[np.triu_indices(X.shape[1], 1)]
        rows = df.apply(tuple, axis=1)
        overlap = []
        for seed in C.SEEDS:
            tr, te, _ = US.split_indices(name, y, seed, subsample=False)
            overlap.append(rows.iloc[te].isin(set(rows.iloc[tr])).mean())
        n_train = [int(y[US.split_indices(name, y, s, False)[0]].sum()) for s in C.SEEDS]
        audit.append(dict(
            dataset=name, N=len(y), d=X.shape[1], n_anomaly=int(y.sum()), anomaly_pct=100 * y.mean(),
            **{f"n_labeled_{int(g*100)}pct_full_train": max(2, US.ceil(n_train[0] * g)) for g in C.LABEL_RATIOS},
            mean_abs_skew=df.skew().abs().mean(), pct_pairs_r_gt_08=100 * np.mean(corr > 0.8),
            missing=int(np.isnan(X).sum()), duplicate_rows=int(df.assign(y=y).duplicated().sum()),
            label_conflicts=int(df.assign(y=y).drop_duplicates().iloc[:, :-1].duplicated().sum()),
            test_rows_seen_in_train_pct=100 * np.mean(overlap),
            max_single_feature_auc=auc.max(),
            sha256=hashlib.sha256((C.DATA_DIR / f"{C.DATASETS[name]}.npz").read_bytes()).hexdigest()))
        for j in range(X.shape[1]):
            risk = "AUC đơn biến >= 0,99: cần rà soát nguồn gốc" if auc[j] >= 0.99 else ""
            dictionary.append(dict(dataset=name, column=f"f{j}", type="numeric", min=X[:, j].min(),
                                   max=X[:, j].max(), n_unique=df[j].nunique(),
                                   single_feature_auc=auc[j], leakage_note=risk))
        dictionary.append(dict(dataset=name, column="y", type="binary", min=0, max=1, n_unique=2,
                               leakage_note="Biến mục tiêu: không đưa vào X"))
    pd.DataFrame(audit).to_csv(C.CSV_DIR / "data_audit.csv", index=False)
    pd.DataFrame(dictionary).to_csv(C.CSV_DIR / "data_dictionary.csv", index=False)
    print(pd.DataFrame(audit).drop(columns="sha256").round(3).T.to_string())
    print(pd.DataFrame(dictionary).query("leakage_note.str.startswith('AUC')", engine="python")[["dataset", "column", "single_feature_auc"]])


if __name__ == "__main__":
    main()
