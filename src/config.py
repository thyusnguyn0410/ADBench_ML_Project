"""Cấu hình khóa"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, RAW_DIR, CSV_DIR = ROOT / "data", ROOT / "results_raw", ROOT / "results_csv"
XAI_DIR, FIG_DIR = ROOT / "models_xai", ROOT / "figures"
ADBENCH_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"

DATASETS = {
    "breastw": "4_breastw", "cardio": "6_cardio", "fault": "12_fault", "musk": "25_musk",
    "thyroid": "38_thyroid", "pageblocks": "27_PageBlocks", "satimage-2": "31_satimage-2",
    "satellite": "30_satellite", "pendigits": "28_pendigits", "shuttle": "32_shuttle",
    "skin": "33_skin", "fraud": "13_fraud",
}
LARGE = ("skin", "fraud")
SUBSAMPLE_SIZE = 50_000

SEEDS = (42, 100, 2026)
TEST_SIZE, VAL_SIZE, MIN_LABELS_FOR_VAL = 0.30, 0.20, 5
LABEL_RATIOS = (0.01, 0.05, 0.10)
NOISE_RATES, IRR_RATIOS = (0.10, 0.20), (0.20, 0.50)

FAMILY = {**{m: "unsupervised" for m in ("pca", "ecod", "iforest", "cblof", "dif")},
          **{m: "semi_supervised" for m in ("deepsad", "devnet", "feawad", "xgbod")},
          **{m: "supervised" for m in ("logreg", "rf", "xgboost", "catboost")}}
OWNER = {**{m: "TV4" for m in ("pca", "ecod", "iforest", "cblof", "dif")},
         **{m: "TV5" for m in ("deepsad", "devnet", "feawad")},
         **{m: "TV6" for m in ("xgbod", "logreg", "rf", "xgboost", "catboost")}}
B_MODELS = ("deepsad", "devnet", "xgbod", "logreg", "rf", "xgboost")
C_MODELS = ("ecod", "iforest", "deepsad", "xgbod", "rf", "xgboost")
NEEDS_TORCH = ("dif", "deepsad", "devnet", "feawad")

COLUMNS = ["dataset", "scenario", "model", "family", "label_ratio", "n_labeled", "noise_rate",
           "n_swapped", "irr_feat_ratio", "seed", "is_subsampled", "auc_pr", "auc_roc",
           "r_precision", "precision_at_5pct", "f1", "runtime_sec", "status"]
TIMEOUT_SEC = 3600
XAI_DATASETS = ("cardio", "breastw", "fraud")
XAI_MODELS = ("ecod", "iforest", "xgbod", "xgboost")
