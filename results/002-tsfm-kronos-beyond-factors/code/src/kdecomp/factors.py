import numpy as np
import pandas as pd

from kinfer.windows import LOOKBACK


NEW_FACTORS = ["rev_5", "max_21", "ivol_20", "skew_20", "range_20", "pvcorr_20", "dev_90"]
DAILY_COLUMNS = [
    "date", "code", "qfq_close", "qfq_high", "qfq_low", "volume", "ret", "suspended",
]


def _stock_factors(daily: pd.DataFrame, market_ret: pd.Series) -> pd.DataFrame:
    close = daily.qfq_close.where(daily.qfq_close.gt(0))
    ret = daily.ret
    ret_window = ret.rolling(20)
    market_var = market_ret.rolling(20).var()
    covariance = ret_window.cov(market_ret)
    # 含截距的一元回归中，残差方差等于收益方差减去回归解释的方差。
    explained = covariance.pow(2).div(market_var.where(market_var.gt(0)))
    explained = explained.mask(market_var.eq(0), 0)
    residual_var = (ret_window.var() - explained).clip(lower=0)
    high = daily.qfq_high.where(daily.qfq_high.gt(0))
    low = daily.qfq_low.where(daily.qfq_low.gt(0))
    volume = daily.volume
    price_volume_corr = close.rolling(20).corr(volume)
    varying = close.rolling(20).std().gt(0) & volume.rolling(20).std().gt(0)
    # Kronos 的输入窗口需要连续 90 个未停牌的交易日。
    active_close = close.where(daily.suspended.eq(False))
    return pd.DataFrame({
        "rev_5": close / close.shift(5) - 1,
        "max_21": ret.rolling(21).max(),
        "ivol_20": residual_var.pow(0.5),
        "skew_20": ret_window.skew(),
        "range_20": np.log(high / low).rolling(20).mean(),
        "pvcorr_20": price_volume_corr.where(varying).clip(-1, 1),
        "dev_90": active_close / active_close.rolling(LOOKBACK).mean() - 1,
    })


def build_new_factors(panel: pd.DataFrame, market: pd.DataFrame,
                      dates: pd.DatetimeIndex) -> pd.DataFrame:
    """在交易日历上计算截至调仓日收盘的七个量价因子。"""
    market_ret = market.set_index("date", verify_integrity=True).csi300_ret.sort_index()
    calendar = market_ret.index
    daily = panel.loc[panel.date.le(dates.max()), DAILY_COLUMNS]
    daily = daily.set_index(["date", "code"], verify_integrity=True).sort_index()
    daily = daily.replace([np.inf, -np.inf], np.nan)
    if not daily.index.get_level_values("date").isin(calendar).all() or not dates.isin(calendar).all():
        raise ValueError("行情和调仓日期必须在市场交易日历内")

    parts = {}
    for code, rows in daily.groupby(level="code", sort=False):
        stock = rows.droplevel("code")
        rebalances = dates[dates.isin(stock.index)]
        if rebalances.empty:
            continue
        stock_market = market_ret.loc[stock.index.min():rebalances.max()]
        aligned = stock.reindex(stock_market.index)
        parts[code] = _stock_factors(aligned, stock_market).loc[rebalances]

    if not parts:
        return pd.DataFrame(index=daily.index[:0], columns=NEW_FACTORS, dtype=float)
    return pd.concat(parts, names=["code", "date"]).reorder_levels(["date", "code"]).sort_index()
