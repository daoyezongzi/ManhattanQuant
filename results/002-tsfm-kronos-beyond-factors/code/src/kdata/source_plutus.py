import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .panel_ts import BASIC_FIELDS, DAILY_FIELDS, clean_ts_stock


ALIAS = "300114.SZ"
SUCCESSOR = "302132.SZ"
INDEX_CODES = {"csi300": "000300.SH", "csi500": "000905.SH", "sse": "000001.SH"}
DAILY_RENAMES = {"volume": "vol", "pct_change": "pct_chg"}
DAILY_COLUMNS = ["open", "high", "low", "close", "pre_close", "volume",
                 "amount", "pct_change", "adj_factor", "turnover_rate", "pe_ttm", "pb", "circ_mv", "is_suspended"]
OFFICIAL_PRICE_COLUMNS = ["pre_close", "up_limit", "down_limit"]


def dataset_path():
    return Path(os.environ["PLUTUS_ROOT"]) / "finData" / "cn_ashare"


def to_panel_code(ticker):
    symbol, exchange = (SUCCESSOR if ticker == ALIAS else ticker).split(".")
    return f"{exchange.lower()}.{symbol}"


def to_plutus_ticker(code):
    exchange, symbol = code.split(".")
    ticker = f"{symbol}.{exchange.upper()}"
    return SUCCESSOR if ticker == ALIAS else ticker


def _read_daily(dataset, start, end, codes, fields, optional_fields=()):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    tickers = {to_plutus_ticker(code) for code in codes}
    if SUCCESSOR in tickers:
        tickers.add(ALIAS)
    frames = []
    for year in range(start.year, end.year + 1):
        partition = ds.dataset(dataset / "daily" / f"{year}.parquet", format="parquet")
        optional_present = [field for field in optional_fields if field in partition.schema.names]
        filters = (ds.field("ticker").isin(sorted(tickers))
                   & (ds.field("trade_date") >= pa.scalar(start.date()))
                   & (ds.field("trade_date") <= pa.scalar(end.date())))
        frame = partition.to_table(columns=["trade_date", "ticker", *fields, *optional_present],
                                   filter=filters).to_pandas()
        for field in optional_fields:
            if field not in frame:
                frame[field] = float("nan")
        frames.append(frame)
    daily = pd.concat(frames, ignore_index=True)
    if daily.duplicated(["trade_date", "ticker"]).any():
        raise ValueError("Plutus 的证券与交易日重复")
    successor_dates = daily.loc[daily.ticker.eq(SUCCESSOR), "trade_date"]
    daily = daily.loc[~(daily.ticker.eq(ALIAS) & daily.trade_date.isin(successor_dates))].copy()
    daily["ticker"] = daily.ticker.replace(ALIAS, SUCCESSOR)
    daily["trade_date"] = pd.to_datetime(daily.trade_date)
    return daily


def read_daily(dataset, start, end, codes):
    return _read_daily(dataset, start, end, codes, DAILY_COLUMNS, optional_fields=("ps_ttm",))


def read_official_prices(dataset, start, end, codes):
    prices = _read_daily(dataset, start, end, codes, OFFICIAL_PRICE_COLUMNS)
    prices["date"] = prices.trade_date
    prices["code"] = prices.ticker.map(to_panel_code)
    return prices.set_index(["date", "code"], verify_integrity=True)[OFFICIAL_PRICE_COLUMNS]


def read_calendar(dataset, start, end):
    calendar = pd.read_parquet(dataset / "reference" / "trade_calendar.parquet")
    open_dates = pd.to_datetime(calendar.loc[calendar.is_open.eq(1), "trade_date"], format="%Y%m%d")
    return pd.DatetimeIndex(open_dates[open_dates.between(start, end)].sort_values(), name="date")


def clean_plutus_stock(daily, meta, calendar, st_history=None):
    active = daily.loc[~daily.is_suspended].rename(columns=DAILY_RENAMES)
    return clean_ts_stock(active[["trade_date", *DAILY_FIELDS]], active[["trade_date", "adj_factor"]],
                          daily[["trade_date", *BASIC_FIELDS]], meta, calendar, st_history,
                          unit_scales=(1, 1, 1))


def read_index_market(dataset, dates):
    index = pq.read_table(dataset / "index" / "index_daily.parquet",
                          columns=["index_code", "trade_date", "close"]).to_pandas()
    index["date"] = pd.to_datetime(index.trade_date)
    market = pd.DataFrame(index=dates)
    for name, ticker in INDEX_CODES.items():
        close = index.loc[index.index_code.eq(ticker)].set_index("date", verify_integrity=True).close
        market[f"{name}_close"] = close.reindex(dates)
        if market[f"{name}_close"].isna().any():
            raise ValueError(f"Plutus 指数 {ticker} 未覆盖全部交易日")
        market[f"{name}_ret"] = market[f"{name}_close"].pct_change(fill_method=None)
    return market
