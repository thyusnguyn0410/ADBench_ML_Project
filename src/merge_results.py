"""Gộp results_raw/ thành res_<TV>_<scenario>.csv, res_all.csv và delta_auc_pr.csv."""
import json
import platform
from importlib.metadata import PackageNotFoundError, version
import pandas as pd
import config as C


def load_raw():
    files = sorted(C.RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit("results_raw/ rỗng: chạy src/runner.py trước.")
    frames = [pd.read_csv(f) for f in files]
    for f, df in zip(files, frames):
        if list(df.columns) != C.COLUMNS:
            raise ValueError(f"{f.name}: sai schema 18 cột")
    out = pd.concat(frames, ignore_index=True)
    key = C.COLUMNS[:5] + ["noise_rate", "irr_feat_ratio", "seed", "is_subsampled"]
    if out.duplicated(key).any():
        raise ValueError("Có lượt chạy trùng khóa")
    return out


def main():
    C.CSV_DIR.mkdir(exist_ok=True)
    df = load_raw()
    df.to_csv(C.CSV_DIR / "res_all.csv", index=False)
    for (tv, sc), g in df.groupby([df.model.map(C.OWNER), df.scenario]):
        g.to_csv(C.CSV_DIR / f"res_{tv}_{sc}.csv", index=False)
    key = ["dataset", "model", "seed", "is_subsampled", "label_ratio"]
    clean = df[(df.scenario == "A") & (df.status == "ok")][key + ["auc_pr"]]
    noisy = df[(df.scenario != "A") & (df.status == "ok")].merge(clean, on=key, suffixes=("", "_clean"))
    noisy["delta_auc_pr"] = noisy.auc_pr_clean - noisy.auc_pr
    noisy["delta_relative"] = noisy.delta_auc_pr / noisy.auc_pr_clean
    noisy.to_csv(C.CSV_DIR / "delta_auc_pr.csv", index=False)
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "adbench_commit": C.ADBENCH_COMMIT, "subsample_size": C.SUBSAMPLE_SIZE}
    for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "pyod", "deepod", "torch", "xgboost", "catboost"):
        try:
            env[pkg] = version(pkg)
        except PackageNotFoundError:
            env[pkg] = None
    (C.CSV_DIR / "environment.json").write_text(json.dumps(env, indent=2))
    print(df.status.value_counts().to_string(), f"\n{len(df)} lượt -> {C.CSV_DIR}")


if __name__ == "__main__":
    main()
