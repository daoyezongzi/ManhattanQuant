import pandas as pd

from .panel import clean_stock


PRICES = ["open", "high", "low", "close", "preclose"]
DAILY_FIELDS = {
    "open": "open", "high": "high", "low": "low", "close": "close", "pre_close": "preclose",
    "vol": "volume", "amount": "amount", "pct_chg": "pctChg",
}
BASIC_FIELDS = {"turnover_rate": "turn", "pe_ttm": "peTTM", "pb": "pbMRQ", "ps_ttm": "psTTM", "circ_mv": "float_mcap"}


def _dates(values):
    return pd.to_datetime(values.astype("string").replace("", pd.NA), format="mixed")


def _by_trade_date(frame, fields, code):
    if frame.empty:
        return pd.DataFrame(columns=list(fields.values()), index=pd.DatetimeIndex([]), dtype="float64")
    typed = frame.loc[:, list(fields)].rename(columns=fields).apply(pd.to_numeric).astype("float64")
    typed.index = pd.DatetimeIndex(_dates(frame.trade_date)).rename(None)
    if typed.index.hasnans or not typed.index.is_unique:
        raise ValueError(f"{code} 的交易日缺失或重复")
    return typed.sort_index()


def build_st_history(name_changes, calendar):
    calendar = pd.DatetimeIndex(calendar)
    history = pd.Series(pd.NA, index=calendar, dtype="boolean")
    if name_changes.empty:
        return history

    changes = pd.DataFrame({
        "start": _dates(name_changes.start_date),
        "end": _dates(name_changes.end_date),
        "name": name_changes.name.astype("string").str.strip(),
    })
    order = ["start"]
    if "ann_date" in name_changes:
        changes["announced"] = _dates(name_changes.ann_date)
        order.append("announced")
    changes = changes.dropna(subset=["start", "name"]).sort_values(order, kind="stable", na_position="first")
    changes = changes.drop_duplicates("start", keep="last")
    if changes.empty:
        return history

    changes["is_st"] = changes.name.str.match(r"^(?:S\*?ST|\*?ST)", case=False)
    dates = pd.DataFrame({"date": calendar})
    matched = pd.merge_asof(dates, changes[["start", "end", "is_st"]], left_on="date", right_on="start")
    known = matched.start.notna() & (matched.end.isna() | matched.date.le(matched.end))
    history.iloc[:] = matched.is_st.where(known).astype("boolean").array
    return history


def clean_ts_stock(daily, factors, basics, meta, calendar, st_history=None, *, unit_scales=(100, 1000, 10000)):
    if daily.empty:
        return pd.DataFrame()

    calendar = pd.DatetimeIndex(calendar).rename(None)
    raw = _by_trade_date(daily, DAILY_FIELDS, meta.code)
    list_date = pd.Timestamp(meta.ipoDate)
    delist_date = pd.Timestamp(meta.outDate)
    if pd.isna(list_date):
        raise ValueError(f"{meta.code} 缺少上市日期")
    if not raw.index.isin(calendar).all():
        raise ValueError(f"{meta.code} 的行情日期不在交易日历内")
    if (raw.index < list_date).any() or (pd.notna(delist_date) and (raw.index > delist_date).any()):
        raise ValueError(f"{meta.code} 的行情日期超出上市期间")

    adjustment = _by_trade_date(factors, {"adj_factor": "adj_factor"}, meta.code).adj_factor.reindex(raw.index)
    if adjustment.isna().any() or adjustment.le(0).any() or adjustment.eq(float("inf")).any():
        raise ValueError(f"{meta.code} 的成交日缺少有效复权因子")
    qfq = raw[PRICES].mul(adjustment.div(adjustment.iloc[-1]), axis=0)

    last_date = delist_date if pd.notna(delist_date) and delist_date <= calendar[-1] else raw.index[-1]
    active = calendar[(calendar >= raw.index[0]) & (calendar <= last_date)]
    suspended = ~active.isin(raw.index)
    raw = raw.reindex(active)
    qfq = qfq.reindex(active)
    for prices in (raw, qfq):
        last_close = prices.close.ffill()
        for column in PRICES:
            prices[column] = prices[column].mask(suspended, last_close)

    volume_scale, amount_scale, market_cap_scale = unit_scales
    raw["volume"] *= volume_scale
    raw["amount"] *= amount_scale
    valuation = _by_trade_date(basics, BASIC_FIELDS, meta.code).reindex(active)
    for column in ["turn", "peTTM", "pbMRQ", "psTTM"]:
        raw[column] = valuation[column]
    for column in ["volume", "amount", "turn", "pctChg"]:
        raw[column] = raw[column].mask(suspended, 0)
    raw["tradestatus"] = (~suspended).astype(float)
    raw["isST"] = 0.0 if st_history is None else st_history.reindex(active).fillna(False).astype(float)

    raw_fields = PRICES + ["volume", "amount", "turn", "tradestatus", "pctChg", "peTTM", "pbMRQ", "psTTM", "isST"]
    for prices in (raw, qfq):
        prices["date"] = active
        prices["code"] = pd.Series(meta.code, index=active, dtype="string")
    result = clean_stock(raw[["date", "code", *raw_fields]], qfq[["date", "code", *PRICES]], meta)
    result["float_mcap_20d"] = valuation.float_mcap.mul(market_cap_scale).rolling(20, min_periods=1).mean().to_numpy()
    return result
