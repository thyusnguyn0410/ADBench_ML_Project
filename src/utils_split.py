"""Nạp dữ liệu, chia tập, tạo nhãn quan sát và nhiễu. Không bước nào đọc nhãn Test để quyết định."""
import math
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import config as C


def ceil(x):
    """math.ceil an toàn với sai số dấu phẩy động (30*0.1 = 3.0000000000000004 -> 3, không phải 4)."""
    return math.ceil(round(x, 9))


def load_dataset(name):
    path = C.DATA_DIR / f"{C.DATASETS[name]}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Thiếu {path}. Chạy: python src/download_data.py")
    with np.load(path, allow_pickle=True) as z:
        X, y = np.asarray(z["X"], dtype=np.float64), np.asarray(z["y"]).ravel().astype(int)
    if len(X) != len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{name}: X/y không hợp lệ")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: có NaN/Inf; phải thêm imputer fit trên Train trước khi chạy")
    return X, y


def split_indices(name, y, seed, subsample=True):
    """Chia 70/30 phân tầng; với skin/fraud lấy MỘT mẫu con Train cố định và lưu chỉ số."""
    tr, te = train_test_split(np.arange(len(y)), test_size=C.TEST_SIZE, stratify=y, random_state=seed)
    is_sub = 0
    if subsample and name in C.LARGE and len(tr) > C.SUBSAMPLE_SIZE:
        path = C.DATA_DIR / f"idx_{name}_s{seed}_n{C.SUBSAMPLE_SIZE}.npy"
        if path.exists():
            sub = np.load(path)
            if not np.isin(sub, tr).all():
                raise ValueError(f"{path} không khớp phép chia hiện tại; kiểm tra phiên bản scikit-learn")
        else:
            sub, _ = train_test_split(tr, train_size=C.SUBSAMPLE_SIZE, stratify=y[tr], random_state=seed)
            np.save(path, sub)
        tr, is_sub = sub, 1
    return tr, te, is_sub


def observed_labels(y_train, label_ratio, noise_rate, seed):
    """Trả về (y_obs, n_labeled, n_swapped). Mẫu chưa gán nhãn = 0."""
    y_obs = np.zeros_like(y_train)
    if label_ratio == 0:
        return y_obs, 0, 0
    rng = np.random.default_rng(seed)
    anom = np.flatnonzero(y_train == 1)
    n_lab = min(len(anom), max(2, ceil(len(anom) * label_ratio)))
    labeled = rng.permutation(anom)[:n_lab]  # cùng seed -> ngân sách nhỏ là tập con của ngân sách lớn
    y_obs[labeled] = 1
    n_swap = ceil(n_lab * noise_rate) if noise_rate > 0 else 0
    if n_swap:
        noise_rng = np.random.default_rng([seed, 1])
        y_obs[noise_rng.choice(labeled, n_swap, replace=False)] = 0
        y_obs[noise_rng.choice(np.flatnonzero(y_train == 0), n_swap, replace=False)] = 1
    return y_obs, n_lab, n_swap


def prepare(name, seed, label_ratio=0.0, noise_rate=0.0, irr_ratio=0.0, subsample=True):
    X, y = load_dataset(name)
    tr, te, is_sub = split_indices(name, y, seed, subsample)
    scaler = StandardScaler().fit(X[tr])
    X_tr, X_te = scaler.transform(X[tr]), scaler.transform(X[te])
    if irr_ratio > 0:
        m = max(1, ceil(X.shape[1] * irr_ratio))
        rng = np.random.default_rng([seed, 2])
        X_tr = np.hstack([X_tr, rng.standard_normal((len(X_tr), m))])
        X_te = np.hstack([X_te, rng.standard_normal((len(X_te), m))])
    y_obs, n_lab, n_swap = observed_labels(y[tr], label_ratio, noise_rate, seed)
    fit_idx, val_idx = np.arange(len(tr)), None
    if n_lab >= C.MIN_LABELS_FOR_VAL:
        fit_idx, val_idx = train_test_split(fit_idx, test_size=C.VAL_SIZE, stratify=y_obs, random_state=seed)
    return dict(X_tr=X_tr, X_te=X_te, y_te=y[te], y_obs=y_obs, fit_idx=fit_idx, val_idx=val_idx,
                n_labeled=n_lab, n_swapped=n_swap, is_subsampled=is_sub,
                contamination=float(y[tr].mean()),  # giả định biết trước, CHỈ dùng cho ngưỡng F1 unsupervised
                train_index=tr, test_index=te)
