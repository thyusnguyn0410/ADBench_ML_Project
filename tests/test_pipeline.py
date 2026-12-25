"""Kiểm tra chống rò rỉ và độ đúng chỉ số trên dữ liệu thật. Chạy: python -m pytest tests -q"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import models as M
import runner as R
import utils_metrics as UM
import utils_split as US


def test_split_and_scaler():
    d = US.prepare("cardio", 42, 0.10)
    assert not set(d["train_index"]) & set(d["test_index"])
    assert np.allclose(d["X_tr"].mean(0), 0, atol=1e-8)
    assert not set(d["fit_idx"]) & set(d["val_idx"])


def test_label_budget_and_noise():
    _, y = US.load_dataset("cardio")
    y1, n1, _ = US.observed_labels(y, 0.10, 0.0, 42)
    y2, n2, s = US.observed_labels(y, 0.10, 0.20, 42)
    assert n1 == n2 == y1.sum() == y2.sum()
    assert (y[y1 == 1] == 1).all() and (y[y2 == 1] == 0).sum() == s
    assert US.ceil(30 * 0.1) == 3


def test_ecod_is_inductive():
    d = US.prepare("cardio", 42)
    m = M.InductiveECOD().fit(d["X_tr"])
    assert np.allclose(m.decision_function(d["X_te"][:1]), m.decision_function(d["X_te"])[:1])


def test_tie_aware_precision():
    y, s = np.array([1, 0, 1, 0]), np.ones(4)
    assert UM.precision_at_k(y, s, 2) == 0.5


def test_job_counts():
    jobs = list(R.jobs("ABC", list(M.C.FAMILY), list(M.C.DATASETS), M.C.SEEDS))
    assert len(jobs) == 1908  # khớp Bảng 3.2
    assert len({R.filename(j, 0) for j in jobs}) == 1908
