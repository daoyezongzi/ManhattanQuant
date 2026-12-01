import numpy as np
import pandas as pd

from .statistics import _dates


def quantile_portfolios(panel: pd.DataFrame, signal_col: str, ret_col: str,
                        n_q: int = 10, weight: str = "equal") -> pd.DataFrame:
    """按信号从低到高等人数分组，计算等权收益与最高组减最低组的收益。"""
    if weight != "equal" or n_q < 2:
        raise ValueError("Expected equal weights and at least two quantiles")
    rows = {}
    for date, group in _dates(panel):
        signal = group[signal_col].replace([np.inf, -np.inf], np.nan).dropna().sort_values(kind="stable")
        means = np.full(n_q, np.nan)
        if len(signal) >= n_q:
            returns = group.loc[signal.index, ret_col].to_numpy(dtype=float)
            for i, bucket in enumerate(np.array_split(returns, n_q)):
                if np.isfinite(bucket).all():
                    means[i] = bucket.mean()
        rows[date] = [*means, means[-1] - means[0]]
    return pd.DataFrame.from_dict(rows, orient="index",
                                  columns=[*(f"q{i+1}" for i in range(n_q)), "long_short"]).rename_axis("date")


def _leg(order: np.ndarray, previous: np.ndarray, k: int, width: int,
         can_open: np.ndarray, can_close: np.ndarray) -> np.ndarray:
    held = previous > 0
    frozen = held & ~can_close
    weights = np.where(frozen, previous, 0.)
    seats = max(0, k - int(frozen.sum()))
    if not seats:
        return weights
    eligible = order[~frozen[order]]
    keep = order[:width]
    keep = keep[held[keep] & ~frozen[keep]][:seats]
    # 新持仓只能来自本期入选组。保留区间仅用于已有持仓。
    entrants = eligible[np.isin(eligible, order[:k]) & ~np.isin(eligible, keep)]
    selected = np.concatenate([keep, entrants[:seats - len(keep)]])
    allocation = max(0., 1 - weights.sum()) / seats
    weights[selected] = np.where(can_open[selected], allocation,
                                 np.minimum(previous[selected], allocation))
    return weights


def backtest_long_short(panel: pd.DataFrame, signal_col: str, ret_col: str,
                        top_frac: float = .1, cost_buy: float = .00125,
                        cost_sell: float = .00175, band: float = 0.,
                        ema_halflife: float | None = None) -> pd.DataFrame:
    """按期调整多头和空头持仓，返回两种策略的收益、买卖成交权重及费用。"""
    if not 0 < top_frac <= .5 or not 0 <= band <= 1 - top_frac or min(cost_buy, cost_sell) < 0:
        raise ValueError("Invalid bucket fraction, band or transaction cost")
    groups = _dates(panel)
    signal = panel[signal_col].replace([np.inf, -np.inf], np.nan).unstack("code").sort_index()
    if ema_halflife is not None:
        signal = signal.ewm(halflife=ema_halflife, adjust=False).mean().where(signal.notna())
    codes = signal.columns
    long = np.zeros(len(codes))
    short = long.copy()
    rows = {}
    for date, group in groups:
        cross = group.droplevel("date").reindex(codes)
        values = signal.loc[date].to_numpy(dtype=float)
        valid = np.flatnonzero(np.isfinite(values))
        order = valid[np.argsort(values[valid], kind="stable")]
        k = min(len(order) // 2, max(1, int(np.floor(top_frac * len(order)))))
        width = max(k, int(np.floor((top_frac + band) * len(order))))
        present = codes.isin(group.index.get_level_values("code"))
        buy = cross["tradable_buy"].eq(True).to_numpy(dtype=bool, na_value=False) if "tradable_buy" in cross else present
        sell = cross["tradable_sell"].eq(True).to_numpy(dtype=bool, na_value=False) if "tradable_sell" in cross else present
        next_long = _leg(order[::-1], long, k, width, buy, sell)
        next_short = _leg(order, short, k, width, sell, buy)
        returns = cross[ret_col].to_numpy(dtype=float, na_value=np.nan)
        row = {}
        for prefix, current, prior in (("long", next_long, long),
                                       ("ls", next_long - next_short, long - short)):
            held = current != 0
            gross = float(current[held] @ returns[held]) if np.isfinite(returns[held]).all() else np.nan
            trade = current - prior
            buys = trade.clip(min=0).sum()
            sells = -trade.clip(max=0).sum()
            cost = cost_buy * buys + cost_sell * sells
            row.update({f"{prefix}_{key}": value for key, value in
                        dict(gross=gross, buy=buys, sell=sells, turnover=buys+sells,
                             cost=cost, net=gross-cost).items()})
        rows[date] = row
        long, short = next_long, next_short
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("date")
