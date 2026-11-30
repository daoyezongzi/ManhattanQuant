"""由日频面板构造周度信号、远期收益、可交易与入选标记，以及第一阶段指标。

时点约定（与 Aletheia T2 一致）：
- 调仓日 t 为每个自然周的最后一个交易日，信号只用截至 t 收盘的信息；
- t+1 开盘买入，持有到下一个调仓日 t' 的次一交易日开盘卖出，周度收益不重叠；
- 停牌期间价格沿用，退市后按最后一个可用前复权收盘价退出。
"""
import numpy as np
import pandas as pd

QUANT_SIGNALS = ["rev_1w", "rev_1m", "turn_20", "vol_20", "ivol_20", "max_5", "amihud_20", "size"]
VALUE_SIGNALS = ["ep", "bp"]
NEUTRAL_SIGNALS = ["mom_12_1", "beta_250"]
ALL_SIGNALS = QUANT_SIGNALS + VALUE_SIGNALS + NEUTRAL_SIGNALS


def wide(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return panel.pivot(index="date", columns="code", values=col).sort_index()


def rebalance_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(dates, index=dates)
    key = dates.to_period("W-SUN")
    return pd.DatetimeIndex(s.groupby(key).max().to_numpy())


def _rolling_moments(x, m, w):
    """x、m 为 (T, N)；返回每个位置向后看 w 行（含当前行）的计数、和、平方和。"""
    xz = np.where(m, x, 0.0)
    def csum(a):
        c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), axis=0)
        return c[w:] - c[:-w]
    pad = np.full((w - 1, x.shape[1]), np.nan)
    n = np.vstack([pad, csum(m.astype(float))])
    s = np.vstack([pad, csum(xz)])
    ss = np.vstack([pad, csum(xz * xz)])
    return n, s, ss


def build_weekly(panel: pd.DataFrame, market_ret: pd.Series) -> pd.DataFrame:
    """panel 至少含 T1 面板字段；market_ret 为按日期索引的市场日收益（等权）。"""
    panel = panel.sort_values(["date", "code"])
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    W = {c: wide(panel, c).reindex(dates) for c in [
        "qfq_open", "qfq_close", "ret", "turn", "amount", "float_mcap_20d", "peTTM", "pbMRQ",
        "high", "low", "close", "open", "preclose"]}
    susp = wide(panel, "suspended").reindex(dates).fillna(True).astype(bool).to_numpy()
    is_st = wide(panel, "is_st").reindex(dates).fillna(False).astype(bool)
    days_listed = wide(panel, "days_listed").reindex(dates)
    up_col = "up_limit" if "up_limit" in panel.columns else None
    up_limit = wide(panel, up_col).reindex(dates) if up_col else None
    codes = W["ret"].columns

    R = W["ret"].to_numpy(float)
    valid = np.isfinite(R) & ~susp
    M = market_ret.reindex(dates).to_numpy(float)[:, None] * np.ones((1, len(codes)))
    Mm = valid & np.isfinite(M)

    n20, s20, ss20 = _rolling_moments(R, valid, 20)
    vol_20 = np.sqrt(np.maximum(ss20 - s20 ** 2 / n20, 0) / (n20 - 1))
    vol_20[n20 < 15] = np.nan

    def resid_stats(w, min_n):
        n, sx, sxx = _rolling_moments(R, Mm, w)
        _, sy, syy = _rolling_moments(M, Mm, w)
        _, sxy, _ = _rolling_moments(np.where(Mm, R * M, 0.0), Mm, w)
        cov = (sxy - sx * sy / n) / (n - 1)
        vy = (syy - sy ** 2 / n) / (n - 1)
        vx = (sxx - sx ** 2 / n) / (n - 1)
        beta = cov / vy
        rv = np.maximum(vx - beta ** 2 * vy, 0) * (n - 1) / np.maximum(n - 2, 1)
        beta[n < min_n] = np.nan
        rv[n < min_n] = np.nan
        return beta, rv

    _, rv20 = resid_stats(20, 15)
    beta_250, _ = resid_stats(250, 150)

    T_ = W["turn"].to_numpy(float)
    nt, st_, _ = _rolling_moments(T_, valid & np.isfinite(T_), 20)
    turn_20 = st_ / nt
    turn_20[nt < 15] = np.nan
    A = W["amount"].to_numpy(float)
    illiq = np.where(valid & (A > 0), np.abs(R) / np.where(A > 0, A, np.nan), np.nan) * 1e8
    na, sa, _ = _rolling_moments(illiq, np.isfinite(illiq), 20)
    amihud_20 = sa / na
    amihud_20[na < 15] = np.nan

    C = W["qfq_close"].ffill().to_numpy(float)
    O = W["qfq_open"].to_numpy(float)
    Cff = C
    rb = rebalance_dates(dates)
    pos = dates.get_indexer(rb)
    rows = []
    T = len(dates)
    for j, (t, i) in enumerate(zip(rb, pos)):
        if i + 1 >= T or j + 1 >= len(rb):
            break
        i_next = pos[j + 1]
        entry, exit_ = i + 1, min(i_next + 1, T - 1)
        if i_next + 1 >= T:
            break
        win = slice(max(i - 19, 0), i + 1)
        Rw = np.where(valid[win], R[win], np.nan)
        cnt = np.isfinite(Rw).sum(0)
        top5 = np.sort(np.where(np.isfinite(Rw), Rw, -np.inf), axis=0)[-5:]
        max_5 = np.where(cnt >= 15, np.where(np.isfinite(top5), top5, np.nan).mean(0), np.nan)

        def lag(k):
            return C[i - k] if i - k >= 0 else np.full(len(codes), np.nan)

        p_in = O[entry]
        p_out = np.where(np.isfinite(O[exit_]) & ~susp[exit_], O[exit_], Cff[exit_])
        p_in_ok = np.isfinite(p_in) & ~susp[entry]
        fwd = np.where(p_in_ok, p_out / p_in - 1, np.nan)
        if up_limit is not None:
            ul = up_limit.iloc[entry].to_numpy(float)
            raw_open = W["open"].iloc[entry].to_numpy(float)
            can_buy = p_in_ok & ~(np.isfinite(ul) & (raw_open >= ul - 1e-6))
        else:
            can_buy = p_in_ok

        pe = W["peTTM"].iloc[i].to_numpy(float)
        pb = W["pbMRQ"].iloc[i].to_numpy(float)
        mcap = W["float_mcap_20d"].iloc[i].to_numpy(float)
        mom_valid = np.isfinite(R[max(i - 249, 0): i + 1]).sum(0) >= 200
        frame = pd.DataFrame({
            "date": t, "code": codes,
            "fwd_ret": fwd,
            "rev_1w": C[i] / lag(5) - 1,
            "rev_1m": C[i] / lag(20) - 1,
            "mom_12_1": np.where(mom_valid, lag(20) / lag(250) - 1, np.nan),
            "turn_20": turn_20[i], "vol_20": vol_20[i], "ivol_20": np.sqrt(rv20[i]),
            "max_5": max_5, "amihud_20": amihud_20[i],
            "size": np.log(np.where(mcap > 0, mcap, np.nan)),
            "ep": np.where(pe > 0, 1 / np.where(pe > 0, pe, np.nan), np.nan),
            "bp": np.where(pb > 0, 1 / np.where(pb > 0, pb, np.nan), np.nan),
            "beta_250": beta_250[i],
            "eligible": (~is_st.iloc[i].to_numpy()) & (days_listed.iloc[i].to_numpy(float) >= 250)
                        & (~susp[i]) & can_buy & np.isfinite(fwd),
        })
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    return out.set_index(["date", "code"]).sort_index()


def exposure(panel: pd.DataFrame, window=None, min_days: int = 120) -> pd.DataFrame:
    """事件前固定的量化暴露：换手分位与负对数流通市值分位的平均，中位数分组。"""
    from .events import EXPOSURE_WINDOW
    lo, hi = window or EXPOSURE_WINDOW
    p = panel[(panel.date >= lo) & (panel.date <= hi) & ~panel.suspended.astype(bool)]
    g = p.groupby("code").agg(turn=("turn", "mean"), mcap=("float_mcap_20d", "mean"), n=("turn", "size"))
    g = g[(g.n >= min_days) & (g.mcap > 0)]
    g["exp_turn"] = g.turn.rank(pct=True)
    g["exp_small"] = (-np.log(g.mcap)).rank(pct=True)
    g["exp"] = (g.exp_turn + g.exp_small) / 2
    g["high"] = g.exp >= g.exp.median()
    return g[["exp_turn", "exp_small", "exp", "high"]]


def first_stage(panel: pd.DataFrame, weekly: pd.DataFrame, market_ret: pd.Series,
                expo: pd.DataFrame, window: int = 20, eff_window: int = 60) -> pd.DataFrame:
    """每周、每个暴露组的第一阶段指标：异象极端组超额联动、CS 价差、VR(5)、AC(1)、Amihud。"""
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    R = wide(panel, "ret").reindex(dates)
    susp = wide(panel, "suspended").reindex(dates).fillna(True).astype(bool)
    R = R.where(~susp)
    E = R.sub(market_ret.reindex(dates), axis=0)
    H = wide(panel, "high").reindex(dates).where(~susp)
    L = wide(panel, "low").reindex(dates).where(~susp)
    Cl = wide(panel, "close").reindex(dates).where(~susp)
    cs = _corwin_schultz(H, L, Cl)
    high_codes = set(expo.index[expo.high])
    low_codes = set(expo.index[~expo.high])
    idx = dates
    rows = []
    for t in weekly.index.get_level_values(0).unique():
        i = idx.get_loc(t)
        if i < eff_window:
            continue
        wk = weekly.loc[t]
        wk = wk[wk.eligible]
        Ew = E.iloc[i - window + 1: i + 1]
        Rw = R.iloc[i - eff_window + 1: i + 1]
        csw = cs.iloc[i - window + 1: i + 1].mean()
        for grp, members in (("high", high_codes), ("low", low_codes)):
            g = wk[wk.index.isin(members)]
            rec = {"date": t, "group": grp}
            comos = []
            for k in QUANT_SIGNALS:
                s = g[k].dropna()
                if len(s) < 100:
                    continue
                q_hi, q_lo = s.quantile(.9), s.quantile(.1)
                c = [_avg_corr(Ew[s.index[s >= q_hi]]), _avg_corr(Ew[s.index[s <= q_lo]])]
                rec[f"como_{k}"] = np.nanmean(c)
                comos.append(rec[f"como_{k}"])
            rec["como_avg"] = np.nanmean(comos) if comos else np.nan
            cols = [c for c in g.index if c in Rw.columns]
            rec["cs_spread"] = csw.reindex(cols).median()
            rec["vr5"] = _vr5(Rw[cols]).median()
            rec["ac1"] = _ac1(Rw[cols]).median()
            rec["log_amihud"] = np.log(g.amihud_20.where(g.amihud_20 > 0)).median()
            rows.append(rec)
    return pd.DataFrame(rows)


def _avg_corr(x: pd.DataFrame) -> float:
    x = x.dropna(axis=1, thresh=int(0.75 * len(x)))
    if x.shape[1] < 10:
        return np.nan
    z = (x - x.mean()) / x.std(ddof=1)
    z = z.fillna(0.0).to_numpy()
    n = z.shape[1]
    tot = z.sum(1)
    var_sum = (tot ** 2).sum() / (len(z) - 1)
    return float((var_sum - n) / (n * (n - 1)))


def _vr5(r: pd.DataFrame) -> pd.Series:
    v1 = r.var(ddof=1)
    r5 = np.log1p(r).rolling(5).sum().iloc[4::5]
    v5 = r5.var(ddof=1)
    return (v5 / (5 * np.log1p(r).var(ddof=1)) - 1).abs().where(r.count() >= 45)


def _ac1(r: pd.DataFrame) -> pd.Series:
    """相邻交易日收益对的一阶自相关（向量化；停牌造成的缺口不跨越拼接）。"""
    x = r.to_numpy(float)
    a, b = x[:-1], x[1:]
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(0)
    a0 = np.where(m, a, 0.0); b0 = np.where(m, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma, mb = a0.sum(0) / n, b0.sum(0) / n
        da, db = np.where(m, a - ma, 0.0), np.where(m, b - mb, 0.0)
        c = (da * db).sum(0) / np.sqrt((da ** 2).sum(0) * (db ** 2).sum(0))
    c[(r.count().to_numpy() < 45)] = np.nan
    return pd.Series(np.abs(c), index=r.columns)


def _corwin_schultz(H: pd.DataFrame, L: pd.DataFrame, C: pd.DataFrame) -> pd.DataFrame:
    """Corwin & Schultz (2012) 两日高低价价差估计，含隔夜调整，负值截为 0。"""
    pc = C.shift(1)
    up = (pc - H).clip(lower=0)
    dn = (L - pc).clip(lower=0)
    H2, L2 = H - up - dn, L - up - dn
    lnr = np.log(H2 / L2)
    beta = lnr ** 2 + lnr.shift(1) ** 2
    gamma = np.log(np.maximum(H2, H2.shift(1)) / np.minimum(L2, L2.shift(1))) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return s.clip(lower=0)
