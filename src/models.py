"""13 mô hình với giao diện chung: fit(X, y_obs) và score(X) (điểm càng cao càng bất thường).
Cấu hình mặc định, không tinh chỉnh siêu tham số; lưu lại trong results_csv/model_configs.json."""
import random
import numpy as np
from scipy.stats import skew
from pyod.models.ecod import ECOD
import config as C


class InductiveECOD(ECOD):
    """ECOD chỉ dùng ECDF của Train. PyOD nối Train với lô Test khi chấm điểm,
    khiến điểm của một mẫu phụ thuộc các mẫu Test khác."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self._set_n_classes(y)
        self.sorted_ = np.sort(X, axis=0)
        self.skew_ = np.sign(skew(X, axis=0))
        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()
        return self

    def contributions(self, X):
        """Đóng góp từng chiều (−log xác suất đuôi), dùng cho điểm và XAI."""
        X = np.asarray(X, dtype=float)
        n, out = len(self.sorted_), np.empty_like(X)
        for j in range(X.shape[1]):
            col = self.sorted_[:, j]
            left = -np.log((np.searchsorted(col, X[:, j], "right") + 1) / (n + 1))
            right = -np.log((n - np.searchsorted(col, X[:, j], "left") + 1) / (n + 1))
            s = self.skew_[j]
            auto = left if s < 0 else right if s > 0 else left + right
            out[:, j] = np.maximum(np.maximum(left, right), auto)
        return out

    def decision_function(self, X):
        return self.contributions(X).sum(axis=1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def torch_device():
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def build(name, seed, y_fit):
    """Tạo mô hình; trọng số lớp tính từ nhãn QUAN SÁT của phần dữ liệu huấn luyện."""
    pos = int(y_fit.sum())
    spw = (len(y_fit) - pos) / max(pos, 1)
    if name == "pca":
        from pyod.models.pca import PCA
        return PCA(random_state=seed)
    if name == "ecod":
        return InductiveECOD()
    if name == "iforest":
        from pyod.models.iforest import IForest
        return IForest(n_estimators=100, random_state=seed)
    if name == "cblof":
        from pyod.models.cblof import CBLOF
        return CBLOF(n_clusters=8, random_state=seed)
    if name == "dif":
        from pyod.models.dif import DIF
        return DIF(random_state=seed, device=torch_device())
    if name in ("deepsad", "devnet", "feawad"):
        from deepod.models.tabular import DeepSAD, DevNet, FeaWAD
        cls = {"deepsad": DeepSAD, "devnet": DevNet, "feawad": FeaWAD}[name]
        return cls(epochs=50, batch_size=64, lr=1e-3, device=torch_device(), verbose=0, random_state=seed)
    if name == "xgbod":
        from pyod.models.hbos import HBOS
        from pyod.models.iforest import IForest
        from pyod.models.pca import PCA
        from pyod.models.xgbod import XGBOD
        base = [InductiveECOD(), IForest(random_state=seed), PCA(random_state=seed), HBOS()]
        return XGBOD(estimator_list=base, standardization_flag_list=[False] * len(base),
                     n_estimators=100, scale_pos_weight=spw, random_state=seed, n_jobs=1)
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                             scale_pos_weight=spw, n_jobs=-1, random_state=seed)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=200, depth=6, auto_class_weights="Balanced",
                                  random_seed=seed, verbose=0, allow_writing_files=False)
    raise ValueError(f"Mô hình không hỗ trợ: {name}. Danh sách: {list(C.FAMILY)}")


def fit(model, name, X, y):
    if C.FAMILY[name] == "unsupervised":
        model.fit(X)
    else:
        model.fit(X, y)
    return model


def score(model, name, X):
    if C.FAMILY[name] == "supervised":
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(model.decision_function(X), dtype=float)
