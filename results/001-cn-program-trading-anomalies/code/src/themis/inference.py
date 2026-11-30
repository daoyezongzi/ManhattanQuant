"""周度截面回归斜率、HAC 事件回归、置换安慰剂与 Holm 校正。"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .events import EVENTS, HALF_WINDOW_WEEKS, PLACEBO_RANGE, Event, excluded, window_design
from .weekly import QUANT_SIGNALS, VALUE_SIGNALS


def _winsor_z(x: np.ndarray) -> np.ndarray:
    lo, hi = np.nanpercentile(x, [1, 99])
    x = np.clip(x, lo, hi)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.full_like(x, np.nan)


def fm_slopes(weekly: pd.DataFrame, signals, groups: dict | None = None, min_n: int = 50) -> pd.DataFrame:
    """每周、每组对每个信号做截面 OLS：fwd_ret ~ z(signal) + z(size) + z(beta_250)。

    信号为 size 时只控制 beta_250。返回列 (signal, group, date, lam, n)。
    groups 为 {组名: 股票代码集合}；None 表示只有全样本组 "all"。
    """
    groups = groups or {}
    out = []
    w = weekly[weekly.eligible]
    for t, g in w.groupby(level=0):
        g = g.droplevel(0)
        sets = {"all": g.index, **{k: g.index[g.index.isin(v)] for k, v in groups.items()}}
        for gname, members in sets.items():
            sub = g.loc[members]
            for k in signals:
                ctrl = ["beta_250"] if k == "size" else ["size", "beta_250"]
                cols = [k] + ctrl
                d = sub[["fwd_ret"] + cols].dropna()
                if len(d) < min_n:
                    continue
                X = np.column_stack([np.ones(len(d))] + [_winsor_z(d[c].to_numpy(float)) for c in cols])
                if not np.isfinite(X).all():
                    continue
                coef, *_ = np.linalg.lstsq(X, d.fwd_ret.to_numpy(float), rcond=None)
                out.append((k, gname, t, coef[1], len(d)))
    return pd.DataFrame(out, columns=["signal", "group", "date", "lam", "n"])


def hac_post(series: pd.Series, design: pd.DataFrame, lags: int = 4) -> dict:
    y = series.reindex(design.index).dropna()
    X = sm.add_constant(design.loc[y.index])
    if len(y) < 20 or X["post"].nunique() < 2:
        return {"beta_post": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": len(y)}
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"beta_post": fit.params["post"], "se": fit.bse["post"], "t": fit.tvalues["post"],
            "p": fit.pvalues["post"], "n": len(y),
            "beta_ann": fit.params.get("ann", np.nan), "p_ann": fit.pvalues.get("ann", np.nan)}


def event_effects(series: pd.Series, events=EVENTS, drop_excluded: bool = True) -> pd.DataFrame:
    """对每个事件估计 β_post，并给出逆方差加权的合并估计（忽略事件间协方差）。"""
    dates = pd.DatetimeIndex(series.dropna().index)
    rows = []
    for e in events:
        r = hac_post(series, window_design(dates, e, drop_excluded=drop_excluded))
        rows.append({"event": e.name, **r})
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["beta_post", "se"])
    if len(ok):
        w = 1 / ok.se ** 2
        b = float((w * ok.beta_post).sum() / w.sum())
        se = float(np.sqrt(1 / w.sum()))
        from scipy.stats import norm
        df = pd.concat([df, pd.DataFrame([{"event": "pooled", "beta_post": b, "se": se, "t": b / se,
                                           "p": 2 * norm.sf(abs(b / se)), "n": int(ok.n.sum())}])],
                       ignore_index=True)
    return df


def placebo_distribution(series: pd.Series, n_draws: int = 500, seed: int = 2026) -> np.ndarray:
    """在事件前区间随机抽伪 Post 起点，返回伪 β_post 的分布。"""
    rng = np.random.default_rng(seed)
    s = series.dropna()
    dates = pd.DatetimeIndex(s.index)
    lo = PLACEBO_RANGE[0] + pd.Timedelta(weeks=HALF_WINDOW_WEEKS)
    hi = PLACEBO_RANGE[1] - pd.Timedelta(weeks=HALF_WINDOW_WEEKS)
    cand = dates[(dates >= lo) & (dates <= hi)]
    if len(cand) == 0:
        return np.array([])
    picks = rng.choice(cand, size=n_draws, replace=True)
    out = []
    for p in picks:
        e = Event("fake", pd.Timestamp(p), None)
        out.append(hac_post(s, window_design(dates, e, drop_excluded=False))["beta_post"])
    return np.array(out, float)


def placebo_p(real: float, dist: np.ndarray) -> float:
    d = dist[np.isfinite(dist)]
    if not len(d) or not np.isfinite(real):
        return np.nan
    return float((np.sum(np.abs(d) >= abs(real)) + 1) / (len(d) + 1))


def pooled_placebo_p(real_pooled: float, dist: np.ndarray, k: int = 3, n_draws: int = 2000,
                     seed: int = 7) -> float:
    """合并估计的置换 p 值：每次从伪分布中抽 k 个取平均。"""
    d = dist[np.isfinite(dist)]
    if len(d) < k or not np.isfinite(real_pooled):
        return np.nan
    rng = np.random.default_rng(seed)
    avg = rng.choice(d, size=(n_draws, k), replace=True).mean(1)
    return float((np.sum(np.abs(avg) >= abs(real_pooled)) + 1) / (n_draws + 1))


def holm(p: pd.Series) -> pd.Series:
    p = p.astype(float)
    order = p.sort_values().index
    m = p.notna().sum()
    adj, running = {}, 0.0
    for r, k in enumerate(order):
        if not np.isfinite(p[k]):
            adj[k] = np.nan
            continue
        running = max(running, min(1.0, (m - r) * p[k]))
        adj[k] = running
    return pd.Series(adj).reindex(p.index)


def mde(series: pd.Series, t_pre: int, t_post: int, lags: int = 4) -> float:
    """MDE ≈ 2.8 σ sqrt(1/T_pre + 1/T_post) sqrt(1 + 2 Σ ρ_j)（5% 双侧，80% 功效）。"""
    s = series.dropna()
    rho = sum(s.autocorr(j) for j in range(1, lags + 1))
    infl = np.sqrt(max(1 + 2 * rho, 1e-6))
    return float(2.8 * s.std(ddof=1) * np.sqrt(1 / t_pre + 1 / t_post) * infl)


def value_benchmark(lam: pd.DataFrame, group_diff: bool = True) -> pd.Series:
    """价值类异象（ep、bp）的平均序列，用于第三重差分。"""
    piv = diff_series(lam) if group_diff else lam[lam.group == "all"].pivot(index="date", columns="signal", values="lam")
    return piv[VALUE_SIGNALS].mean(1)


def diff_series(lam: pd.DataFrame) -> pd.DataFrame:
    """D^k_t = λ_high − λ_low，宽表：行=周，列=信号。"""
    hi = lam[lam.group == "high"].pivot(index="date", columns="signal", values="lam")
    lo = lam[lam.group == "low"].pivot(index="date", columns="signal", values="lam")
    return (hi - lo).dropna(how="all")
