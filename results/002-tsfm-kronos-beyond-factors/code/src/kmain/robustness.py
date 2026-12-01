import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from kreval.statistics import _hac


def pre_post_difference(pre: pd.Series, post: pd.Series, lags: int = 4) -> dict:
    """按日期顺序回归 IC 对截距与前期指示变量，报告前期均值减去后期均值。"""
    pre = pre.replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    post = post.replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    if not pre.index.is_unique or not post.index.is_unique:
        raise ValueError("Expected one IC per rebalance date")
    if len(pre) and len(post) and pre.index.max() >= post.index.min():
        raise ValueError("The pre period must precede the post period")
    result = dict(pre_mean=pre.mean(), post_mean=post.mean(), difference=pre.mean() - post.mean(),
                  se=np.nan, t=np.nan, p=np.nan, n_pre=len(pre), n_post=len(post))
    if min(len(pre), len(post)) < 2:
        return result
    y = pd.concat([pre, post])
    design = np.column_stack([np.ones(len(y)), y.index.isin(pre.index)])
    fit = _hac(y, design, lags)
    result.update(se=fit.bse[1], t=fit.tvalues[1], p=fit.pvalues[1])
    return result


def holm_adjust(pvalues: pd.Series) -> pd.Series:
    """对已取得 p 值的稳健性检验统一进行 Holm 校正。"""
    observed = pvalues.dropna()
    if not observed.between(0, 1).all():
        raise ValueError("Expected p-values in [0, 1]")
    adjusted = pd.Series(np.nan, index=pvalues.index, name="p_holm")
    if len(observed):
        adjusted.loc[pvalues.notna()] = multipletests(observed, method="holm")[1]
    return adjusted


def official_tradability(index: pd.MultiIndex, daily: pd.DataFrame, official_prices: pd.DataFrame) -> pd.DataFrame:
    """在下一市场交易日按官方限价与不复权开盘价重新计算买卖标记。"""
    if index.names != ["date", "code"] or not index.is_unique:
        raise ValueError("Expected unique (date, code) keys")
    calendar = pd.DatetimeIndex(daily.date.unique()).sort_values()
    dates = index.get_level_values("date").unique()
    positions = calendar.get_indexer(dates)
    if (positions < 0).any() or (positions + 1 >= len(calendar)).any():
        raise ValueError("A rebalance date or its next trading day is missing")
    entry_dates = calendar[positions + 1]
    sessions = pd.Series(entry_dates, index=dates)
    entry_index = pd.MultiIndex.from_arrays(
        [index.get_level_values("date").map(sessions), index.get_level_values("code")],
        names=index.names,
    )
    bars = daily.loc[daily.date.isin(entry_dates)].set_index(["date", "code"], verify_integrity=True)
    bars = bars.reindex(entry_index)
    opened = (bars.suspended.eq(False) & bars.open.gt(0) & bars.preclose.gt(0)
              & bars.qfq_open.gt(0) & (bars.outDate.isna() | bars.outDate.ge(entry_index.get_level_values("date"))))

    bounds = official_prices[["up_limit", "down_limit"]].reindex(entry_index)
    missing = opened & ~(np.isfinite(bounds) & bounds.gt(0)).all(axis=1)
    if missing.any():
        raise ValueError(f"Missing official price limits for trading rows: {list(entry_index[missing][:10])}")
    cents = (bars.open * 100).round()
    flags = pd.DataFrame({
        "tradable_buy": opened & cents.lt((bounds.up_limit * 100).round()),
        "tradable_sell": opened & cents.gt((bounds.down_limit * 100).round()),
    })
    flags.index = index
    return flags


def tradability_changes(weekly: pd.DataFrame, official_flags: pd.DataFrame, masks: dict) -> pd.DataFrame:
    """分母为各样本范围内的全部合资格记录，一行可同时改变买卖标记。"""
    if not weekly.index.equals(official_flags.index):
        raise ValueError("Expected official flags for every weekly row in index order")
    changed_buy = weekly.tradable_buy.ne(official_flags.tradable_buy)
    changed_sell = weekly.tradable_sell.ne(official_flags.tradable_sell)
    rows = []
    for scope, mask in masks.items():
        eligible = weekly.eligible & mask
        any_change = (changed_buy | changed_sell).loc[eligible]
        rows.append(dict(scope=scope, eligible_rows=len(any_change), changed_rows=int(any_change.sum()),
                         changed_share=any_change.mean(), buy_changed=int(changed_buy.loc[eligible].sum()),
                         sell_changed=int(changed_sell.loc[eligible].sum())))
    return pd.DataFrame(rows)
