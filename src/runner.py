"""Chạy thực nghiệm. Mỗi lượt = 1 file CSV; lượt đã status=ok sẽ được bỏ qua (chạy lại khi rớt Colab).
Ví dụ: python src/runner.py --scenario A --models logreg rf --datasets cardio --seeds 42"""
import argparse
import itertools
import signal
import sys
import time
import traceback
import joblib
import pandas as pd
import config as C
import models as M
import utils_metrics as UM
import utils_split as US


HAS_ALARM = hasattr(signal, "SIGALRM")


class Timeout(BaseException):
    pass


def _alarm(*_):
    raise Timeout()


def jobs(scenarios, names, datasets, seeds, full_train=False):
    for sc, m, d, s in itertools.product(scenarios, names, datasets, seeds):
        unsup = C.FAMILY[m] == "unsupervised"
        if sc == "A":
            grid = [(g, 0.0, 0.0) for g in ((0.0,) if unsup else C.LABEL_RATIOS)]
        elif sc == "B":
            grid = [(0.10, r, 0.0) for r in C.NOISE_RATES] if m in C.B_MODELS else []
        else:
            grid = [(0.0 if unsup else 0.10, 0.0, r) for r in C.IRR_RATIOS] if m in C.C_MODELS else []
        for g, noise, irr in grid:
            if not full_train or (d in C.LARGE and m not in C.NEEDS_TORCH + ("xgbod", "cblof")):
                yield dict(scenario=sc, model=m, dataset=d, seed=s, label_ratio=g,
                           noise_rate=noise, irr_feat_ratio=irr)


def filename(j, is_sub):
    """Tên có đủ γ/ρ/r để các mức không ghi đè nhau."""
    return (f"{j['model']}_{j['dataset']}_{j['scenario']}_s{j['seed']}_g{round(j['label_ratio']*100):02d}"
            f"_n{round(j['noise_rate']*100):02d}_i{round(j['irr_feat_ratio']*100):02d}_sub{is_sub}.csv")


def run_one(j, full_train=False, save_xai=True):
    name = j["model"]
    is_sub = int(j["dataset"] in C.LARGE and not full_train)
    path = C.RAW_DIR / filename(j, is_sub)
    if path.exists() and pd.read_csv(path).status.iloc[0] == "ok":
        return "skip"
    row = {**{c: None for c in C.COLUMNS}, **j, "family": C.FAMILY[name], "is_subsampled": is_sub}
    try:
        if HAS_ALARM:  # Windows không có SIGALRM: chạy không giới hạn thời gian
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(C.TIMEOUT_SEC)
        M.set_seed(j["seed"])
        data = US.prepare(j["dataset"], j["seed"], j["label_ratio"], j["noise_rate"],
                          j["irr_feat_ratio"], subsample=not full_train)
        row.update(n_labeled=data["n_labeled"], n_swapped=data["n_swapped"])
        unsup = C.FAMILY[name] == "unsupervised"
        fit_idx = slice(None) if unsup else data["fit_idx"]
        X_fit, y_fit = data["X_tr"][fit_idx], data["y_obs"][fit_idx]

        t0 = time.perf_counter()
        model = M.fit(M.build(name, j["seed"], y_fit), name, X_fit, y_fit)
        s_te = M.score(model, name, data["X_te"])
        row["runtime_sec"] = time.perf_counter() - t0

        if unsup:
            thr = UM.rate_threshold(M.score(model, name, X_fit), data["contamination"])
        elif data["val_idx"] is not None:
            v = data["val_idx"]
            thr = UM.best_f1_threshold(data["y_obs"][v], M.score(model, name, data["X_tr"][v]))
        else:  # quá ít nhãn để tách Validation: ngưỡng theo tỷ lệ nhãn quan sát
            thr = UM.rate_threshold(M.score(model, name, X_fit), y_fit.mean())
        row.update(UM.evaluate(data["y_te"], s_te, thr), status="ok")

        if (save_xai and not full_train and j["seed"] == 42 and j["noise_rate"] == 0 and j["irr_feat_ratio"] == 0
                and name in C.XAI_MODELS and j["dataset"] in C.XAI_DATASETS
                and j["label_ratio"] in (0.0, 0.10)):
            joblib.dump(dict(model=model, threshold=thr, train_index=data["train_index"],
                             test_index=data["test_index"]), C.XAI_DIR / f"{name}_{j['dataset']}.joblib",
                        compress=3)
    except Timeout:
        row["status"] = "timeout"
    except Exception:
        row["status"] = "failed"
        print(f"[LỖI] {path.name}\n{traceback.format_exc()}", file=sys.stderr)
    finally:
        if HAS_ALARM:
            signal.alarm(0)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame([row])[C.COLUMNS].to_csv(tmp, index=False)
    tmp.replace(path)
    return row["status"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    p.add_argument("--models", nargs="+", default=list(C.FAMILY), choices=list(C.FAMILY))
    p.add_argument("--datasets", nargs="+", default=list(C.DATASETS), choices=list(C.DATASETS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    p.add_argument("--full-train", action="store_true", help="Ablation scalability trên skin/fraud")
    a = p.parse_args()
    for d in (C.RAW_DIR, C.XAI_DIR):
        d.mkdir(exist_ok=True)
    todo = list(jobs(a.scenario, a.models, a.datasets, a.seeds, a.full_train))
    count = {}
    for i, j in enumerate(todo, 1):
        status = run_one(j, a.full_train)
        count[status] = count.get(status, 0) + 1
        if status != "skip":
            print(f"{i}/{len(todo)} {filename(j, int(j['dataset'] in C.LARGE and not a.full_train))} {status}", flush=True)
    print("Tổng kết:", count)


if __name__ == "__main__":
    main()
