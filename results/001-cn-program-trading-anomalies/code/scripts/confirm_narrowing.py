"""探索性分析（不在预注册内）：高−低量化暴露的异象斜率差是否随时间收窄。

检验分组方式是否会制造机械效应：
  fixed_2223 ：主分析口径，2022-07~2023-06 固定分组；
  fixed_1920 ：2019-07~2020-06 固定分组（分组窗口放在样本前端）；
  rolling    ：每个自然年 Y 用 Y-1 年的数据重新分组（只用当时已知信息）。
对每种口径的 D^k_t 做 D = a + b·年数 + e（NW 8 阶），并报告分年均值。价值类与中性异象作为对照。
输出 outputs/narrowing_trend.csv、outputs/narrowing_yearly.csv、outputs/fig_narrowing.png。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from themis.inference import diff_series, fm_slopes  # noqa: E402
from themis.weekly import ALL_SIGNALS, QUANT_SIGNALS, exposure  # noqa: E402

CLEAN, OUT = ROOT / "data" / "clean", ROOT / "outputs"


def groups(expo):
    hi = expo.exp >= expo.exp.median()
    return {"high": set(expo.index[hi]), "low": set(expo.index[~hi])}


def trend(series, lags=8):
    s = series.dropna()
    t = (s.index - pd.Timestamp("2019-01-01")).days / 365.25
    fit = sm.OLS(s.to_numpy(), sm.add_constant(np.asarray(t))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return fit.params[1], fit.bse[1], fit.pvalues[1], len(s)


def main():
    panel = pd.read_parquet(CLEAN / "panel_daily.parquet",
                            columns=["date", "code", "turn", "float_mcap_20d", "suspended"])
    weekly = pd.read_parquet(CLEAN / "weekly.parquet")
    specs = {}
    specs["fixed_2223"] = diff_series(pd.read_parquet(CLEAN / "lam_main.parquet"))
    g1920 = groups(exposure(panel, (pd.Timestamp("2019-07-01"), pd.Timestamp("2020-06-30"))))
    specs["fixed_1920"] = diff_series(fm_slopes(weekly, ALL_SIGNALS, g1920))
    parts = []
    years = sorted(weekly.index.get_level_values(0).year.unique())
    for y in years:
        if y == years[0]:
            continue
        ex = exposure(panel, (pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y - 1}-12-31")))
        wy = weekly[weekly.index.get_level_values(0).year == y]
        parts.append(fm_slopes(wy, ALL_SIGNALS, groups(ex)))
    specs["rolling"] = diff_series(pd.concat(parts, ignore_index=True))

    rows, yearly = [], []
    for name, D in specs.items():
        D.index = pd.to_datetime(D.index)
        for k in ALL_SIGNALS:
            if k not in D:
                continue
            for sample, s in (("all", D[k]), ("to_2025", D[k][D.index < "2026-01-01"])):
                b, se, p, n = trend(s)
                rows.append({"spec": name, "signal": k, "sample": sample, "slope_bp_per_year": b * 1e4,
                             "se_bp": se * 1e4, "p": p, "n_weeks": n, "quant": k in QUANT_SIGNALS})
        y = (D.groupby(D.index.year).mean() * 1e4).round(1)
        y.insert(0, "spec", name)
        yearly.append(y.reset_index(names="year"))
    tr = pd.DataFrame(rows)
    tr.to_csv(OUT / "narrowing_trend.csv", index=False, float_format="%.4g")
    pd.concat(yearly).to_csv(OUT / "narrowing_yearly.csv", index=False)
    piv = tr[(tr["sample"] == "all")].pivot(index="signal", columns="spec", values="slope_bp_per_year").round(1)
    pv = tr[(tr["sample"] == "all")].pivot(index="signal", columns="spec", values="p").round(3)
    print(piv.join(pv, rsuffix="_p").to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    colors = {"fixed_2223": "#2a78d6", "fixed_1920": "#eb6834", "rolling": "#1baf7a"}
    labels = {"fixed_2223": "固定分组 2022–23（主分析）", "fixed_1920": "固定分组 2019–20", "rolling": "逐年滚动分组"}
    yr = pd.concat(yearly)
    fig, axes = plt.subplots(2, 4, figsize=(12.8, 5.2), sharex=True)
    for ax, k in zip(axes.ravel(), QUANT_SIGNALS):
        for name in specs:
            d = yr[yr.spec == name].set_index("year")[k]
            ax.plot(d.index, d.values, color=colors[name], lw=2, marker="o", ms=4, label=labels[name])
        ax.axhline(0, color="#52514e", lw=0.6)
        ax.set_title(k, loc="left", fontsize=9)
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0, 0].set_ylabel("高−低暴露斜率差（基点/周，年均）")
    axes[1, 0].set_ylabel("高−低暴露斜率差（基点/周，年均）")
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig_narrowing.png", dpi=160)


if __name__ == "__main__":
    main()
