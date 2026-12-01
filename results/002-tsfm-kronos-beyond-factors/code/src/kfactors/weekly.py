import numpy as np
import pandas as pd


FACTOR_COLUMNS = (
    "size", "ep", "ep_neg", "bp", "mom_12_1", "rev_1m", "vol_20",
    "turn_20", "amihud_20", "beta_252", "industry",
)
MEMBERSHIP_COLUMNS = ("in_csi300", "in_csi500", "in_csi1000")
UNIVERSES = ("all", "csi300", "csi500", "csi800", "csi1000", "csi1800")
DAILY_COLUMNS = (
    "date", "code", "qfq_open", "qfq_close", "open", "preclose", "outDate",
    "is_st", "days_listed", "suspended", "float_mcap_20d", "peTTM", "pbMRQ",
    "ret", "turn", "amount", "industry",
)


def _stock_weekly(stock, code, market_ret, rebalances):
    first, last = stock.index.min(), stock.index.max()
    rebalances = rebalances[(rebalances >= first) & (rebalances <= last)]
    rebalances = rebalances[rebalances.isin(stock.index)]
    if rebalances.empty:
        return pd.DataFrame()

    calendar = market_ret.loc[first:].index
    daily = stock.reindex(calendar)
    close = daily.qfq_close
    ret = daily.ret
    market = market_ret.reindex(calendar).where(ret.notna())
    market_window = market.rolling(252, min_periods=150)
    market_var = market_window.var()
    previous_month = close.shift(21)
    valid_history = close.notna().shift(1).rolling(252).sum().ge(200)
    weekly = pd.DataFrame({
        "size": np.log(daily.float_mcap_20d.where(daily.float_mcap_20d.gt(0))),
        "ep": 1 / daily.peTTM.where(daily.peTTM.gt(0)),
        "ep_neg": daily.peTTM.le(0),
        "bp": 1 / daily.pbMRQ.where(daily.pbMRQ.gt(0)),
        "mom_12_1": (previous_month / close.shift(252) - 1).where(valid_history),
        "rev_1m": close / previous_month - 1,
        "vol_20": ret.rolling(20, min_periods=15).std(),
        "turn_20": daily.turn.rolling(20, min_periods=1).mean(),
        "amihud_20": (ret.abs() / daily.amount.where(daily.amount.gt(0))).rolling(
            20, min_periods=1,
        ).mean() * 1e8,
        "beta_252": market_window.cov(ret) / market_var.where(market_var.gt(0)),
        "industry": daily.industry,
        "is_st": daily.is_st,
        "days_listed": daily.days_listed,
        "suspended_t": daily.suspended,
        "qfq_close_t": close,
    }).loc[rebalances]

    suspended = ~daily.suspended.eq(False).fillna(False)
    quoted_open = daily.qfq_open.where(daily.qfq_open.gt(0))
    carried_open = quoted_open.where(~suspended).ffill().fillna(quoted_open.ffill())
    entry_open = quoted_open.where(~suspended, carried_open)
    exit_open = carried_open
    delisted = pd.to_datetime(stock.outDate).min()
    exit_close = close.ffill()
    if pd.notna(delisted):
        after_delisting = calendar > delisted
        terminal = after_delisting | ((calendar == delisted) & quoted_open.isna())
        exit_close = close.mask(after_delisting).ffill()
        exit_open = carried_open.where(~terminal, exit_close)
        entry_open = entry_open.mask(terminal)

    weekly["fwd_ret_5"] = (exit_open.shift(-6) / entry_open.shift(-1) - 1).loc[rebalances]
    weekly["fwd_ret_5_close"] = (exit_close.shift(-5) / close - 1).loc[rebalances]

    # 与 T1 一致，按整数分计算涨跌停价，价差至少为一分钱。
    if code.startswith("sh.688"):
        board_rate = 20
    elif code.startswith("sz.30"):
        board_rate = np.where(calendar >= pd.Timestamp("2020-08-24"), 20, 10)
    else:
        board_rate = 10
    rate = np.where(daily.is_st.eq(True), 5, board_rate)
    previous_cents = (daily.preclose * 100).round()
    open_cents = (daily.open * 100).round()
    up = ((previous_cents * (100 + rate) + 50) // 100).clip(lower=previous_cents + 1)
    down = ((previous_cents * (100 - rate) + 50) // 100).clip(upper=previous_cents - 1)
    trading = ~suspended & entry_open.notna() & open_cents.gt(0) & previous_cents.gt(0)
    weekly["tradable_buy"] = (trading & open_cents.lt(up)).shift(-1).loc[rebalances]
    weekly["tradable_sell"] = (trading & open_cents.gt(down)).shift(-1).loc[rebalances]
    return weekly


def _universe_flags(index, universe_pit):
    flags = pd.DataFrame(False, index=index, columns=list(MEMBERSHIP_COLUMNS))
    if universe_pit is None or universe_pit.empty:
        return flags

    pit = universe_pit.reset_index() if "date" not in universe_pit else universe_pit
    pit_dates = pd.to_datetime(pit.date)
    coverage = pd.DatetimeIndex(pit_dates.unique()).sort_values()
    dates = index.get_level_values("date")
    asof = coverage.asof_locs(dates, np.ones(len(coverage), dtype=bool))
    covered = (asof >= 0) & (dates <= coverage[-1])
    snapshot_dates = coverage.take(asof[covered])
    codes = index.get_level_values("code")[covered]
    lookup = pd.MultiIndex.from_arrays([snapshot_dates, codes], names=index.names)
    needed = pit_dates.isin(snapshot_dates.unique()) & pit.code.isin(codes.unique())
    members = pit.loc[needed, ["code", *MEMBERSHIP_COLUMNS]].assign(date=pit_dates[needed])
    members = members.set_index(["date", "code"], verify_integrity=True)
    flags.loc[covered, :] = members[list(MEMBERSHIP_COLUMNS)].reindex(
        lookup, fill_value=False,
    ).to_numpy(dtype=bool)
    return flags


def build_weekly_factors(panel, market, universe_pit=None, *, universe="csi800"):
    """以市场交易日历生成周度因子、执行标记和收益，缺少 PIT 时使用全样本。"""
    if universe not in UNIVERSES:
        raise ValueError(f"Unknown universe {universe!r}. Expected one of {UNIVERSES}.")
    panel = panel.reset_index() if "date" not in panel else panel
    daily = panel.loc[:, list(DAILY_COLUMNS)].copy()
    daily["date"] = pd.to_datetime(daily.date)
    daily = daily.set_index(["date", "code"], verify_integrity=True).sort_index()
    market_ret = market.set_index("date").csi300_ret if "date" in market else market.csi300_ret.copy()
    market_ret.index = pd.DatetimeIndex(market_ret.index, name="date")
    market_ret = market_ret.sort_index()
    calendar = market_ret.index
    if not calendar.is_unique or not daily.index.get_level_values("date").isin(calendar).all():
        raise ValueError("Expected unique market dates covering every panel date.")

    week_ends = calendar[~calendar.to_period("W-SUN").duplicated(keep="last")]
    rebalances = week_ends[week_ends.isin(calendar[:-6])]
    parts = {}
    for code, stock in daily.groupby(level="code", sort=False):
        weekly = _stock_weekly(stock.droplevel("code"), code, market_ret, rebalances)
        if not weekly.empty:
            parts[code] = weekly

    if not parts:
        raise ValueError("No weekly observations with a complete market return horizon.")
    result = pd.concat(parts, names=["code", "date"]).reorder_levels(["date", "code"]).sort_index()
    bool_columns = ["is_st", "suspended_t", "tradable_buy", "tradable_sell"]
    result[bool_columns] = result[bool_columns].astype(bool)
    result["days_listed"] = result.days_listed.astype("Int64")
    result[list(MEMBERSHIP_COLUMNS)] = _universe_flags(result.index, universe_pit)
    result["in_csi800"] = result.in_csi300 | result.in_csi500
    in_universe = True
    if universe_pit is not None and universe != "all":
        if universe == "csi1800":
            in_universe = result.in_csi800 | result.in_csi1000
        else:
            in_universe = result[f"in_{universe}"]
    result["eligible"] = (
        in_universe & ~result.is_st & result.days_listed.ge(250) & ~result.suspended_t
    ).fillna(False).astype(bool)
    return result
