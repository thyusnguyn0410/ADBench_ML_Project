"""Bảng tổng hợp, kiểm định Friedman/Wilcoxon-Holm, xếp hạng theo nhóm D và biểu đồ."""
import itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon
import config as C

GROUPS = {"i_extreme": ["fraud", "satimage-2", "pendigits", "thyroid"],
          "ii_medium": ["shuttle", "pageblocks", "cardio"],
          "iii_high": ["skin", "satellite", "fault", "breastw"],
          "iv_dim36": ["musk", "satimage-2", "satellite"]}


def save(name):
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / name, dpi=300)
    plt.close()


def block_table(d):
    """Dataset x model (trung bình 3 seed). Chỉ giữ mô hình đủ 36/36 lượt ok."""
    ok = d[d.status == "ok"]
    n = ok.groupby("model").size()
    ok = ok[ok.model.isin(n[n == len(C.DATASETS) * len(C.SEEDS)].index)]
    return ok.groupby(["dataset", "model"]).auc_pr.mean().unstack()


def holm(pairs):
    pairs = pairs.sort_values("p").reset_index(drop=True)
    pairs["p_holm"] = (pairs.p * (len(pairs) - pairs.index)).cummax().clip(upper=1)
    return pairs


def main():
    C.FIG_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(C.CSV_DIR / "res_all.csv")
    main_df = df[~(df.dataset.isin(C.LARGE) & (df.is_subsampled == 0))]
    a = main_df[main_df.scenario == "A"]
    ok = a[a.status == "ok"]

    metrics = ["auc_pr", "auc_roc", "r_precision", "precision_at_5pct", "f1", "runtime_sec"]
    summary = ok.groupby(["model", "label_ratio"])[metrics].mean()
    summary["auc_pr_std"] = ok.groupby(["model", "label_ratio"]).auc_pr.std()
    summary["n_ok"] = ok.groupby(["model", "label_ratio"]).size()
    summary.to_csv(C.CSV_DIR / "table_scenario_A.csv")

    friedman, pairwise, ranks = [], [], []
    settings = [("A", 0.0, 0, 0), ("A", 0.01, 0, 0), ("A", 0.05, 0, 0), ("A", 0.10, 0, 0),
                ("B", 0.10, 0.20, 0), ("C", None, 0, 0.50)]
    for sc, g, noise, irr in settings:
        d = main_df[(main_df.scenario == sc) & (main_df.noise_rate == noise) & (main_df.irr_feat_ratio == irr)]
        if g is not None:
            d = d[d.label_ratio == g]
        t = block_table(d)
        tag = f"{sc}_g{g}_n{noise}_i{irr}"
        if t.shape[0] < len(C.DATASETS) or t.shape[1] < 3:
            continue
        stat, p = friedmanchisquare(*[t[m] for m in t])
        friedman.append(dict(setting=tag, k=t.shape[1], n_datasets=t.shape[0], chi2=stat, p=p,
                             models=" ".join(t.columns)))
        res = []
        for m1, m2 in itertools.combinations(t.columns, 2):
            res.append(dict(setting=tag, m1=m1, m2=m2, median_diff=(t[m1] - t[m2]).median(),
                            p=wilcoxon(t[m1], t[m2]).pvalue if (t[m1] != t[m2]).any() else 1.0))
        h = holm(pd.DataFrame(res))
        h["friedman_rejected"] = p < 0.05
        pairwise.append(h)
    pd.DataFrame(friedman).to_csv(C.CSV_DIR / "friedman.csv", index=False)
    pd.concat(pairwise).to_csv(C.CSV_DIR / "wilcoxon_holm.csv", index=False)

    # Kịch bản D: unsupervised ở γ=0, mô hình có nhãn ở γ=10%
    base = ok[((ok.family == "unsupervised") & (ok.label_ratio == 0)) | (ok.label_ratio == 0.10)]
    t = block_table(base)
    r = t.rank(axis=1, ascending=False)
    ranks = pd.DataFrame({"global": r.mean(), **{g: r.loc[v].mean() for g, v in GROUPS.items()}})
    ranks.loc["spearman_vs_global"] = [spearmanr(ranks["global"], ranks[c]).statistic for c in ranks]
    ranks.round(3).to_csv(C.CSV_DIR / "ranks_by_group.csv")

    # Biểu đồ
    plt.figure(figsize=(9, 5))
    m = ok.groupby(["model", "label_ratio"]).auc_pr.mean().unstack(0)
    for name in m:
        s = m[name].dropna()
        if C.FAMILY[name] == "unsupervised":
            plt.axhline(s.iloc[0], ls=":", lw=1, color=f"C{list(m).index(name)}", label=name)
        else:
            plt.plot(s.index * 100, s.values, "o-", color=f"C{list(m).index(name)}", label=name)
    plt.xlabel("Ngân sách nhãn (%)")
    plt.ylabel("AUC-PR trung bình")
    plt.legend(ncol=2, fontsize=8)
    save("auc_pr_vs_label_ratio.png")

    rt = base.groupby("model")[["runtime_sec", "auc_pr"]].mean()
    plt.figure(figsize=(7, 5))
    plt.scatter(rt.runtime_sec, rt.auc_pr)
    for name, row in rt.iterrows():
        plt.annotate(name, (row.runtime_sec, row.auc_pr))
    plt.xscale("log")
    plt.xlabel("Thời gian fit+predict (giây, log)")
    plt.ylabel("AUC-PR trung bình")
    save("runtime_tradeoff.png")

    delta = pd.read_csv(C.CSV_DIR / "delta_auc_pr.csv")
    delta = delta[~(delta.dataset.isin(C.LARGE) & (delta.is_subsampled == 0))]
    for sc, col, name in [("B", "noise_rate", "delta_label_noise"), ("C", "irr_feat_ratio", "delta_irrelevant")]:
        d = delta[delta.scenario == sc].groupby(["model", col]).delta_auc_pr.mean().unstack()
        d.to_csv(C.CSV_DIR / f"table_{name}.csv")
        d.plot.bar(figsize=(8, 4))
        plt.ylabel("ΔAUC-PR (sạch − nhiễu)")
        save(f"{name}.png")

    order = ranks.drop("spearman_vs_global").sort_values("global")
    plt.figure(figsize=(8, 5))
    plt.imshow(order, aspect="auto", cmap="viridis_r")
    plt.xticks(range(order.shape[1]), order.columns, rotation=20)
    plt.yticks(range(len(order)), order.index)
    for i, j in itertools.product(range(len(order)), range(order.shape[1])):
        plt.text(j, i, f"{order.iat[i, j]:.1f}", ha="center", va="center", color="red", fontsize=8)
    plt.colorbar(label="Hạng trung bình")
    save("rank_by_group.png")

    print(summary.auc_pr.unstack().round(4).to_string())
    print(pd.DataFrame(friedman)[["setting", "k", "chi2", "p"]].to_string())
    print(ranks.round(2).to_string())


if __name__ == "__main__":
    main()
