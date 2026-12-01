from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import pandas as pd


INDEXES = ("csi300", "csi500", "csi1000")
PLUTUS_DATA = Path(__file__).resolve().parents[2].parent / "Plutus" / "finData"
MEMBERSHIP_END = pd.Timestamp("2026-08-12")
UNIVERSES = {"csi300": INDEXES[:1], "csi800": INDEXES[:2], "csi1800": INDEXES}


def to_baostock(ticker: str) -> str | None:
    match = re.fullmatch(r"([0-9]{6})\.(SH|SZ|BJ)", ticker)
    if match is None:
        raise ValueError(f"无效的 Plutus 股票代码 {ticker}")
    number, exchange = match.groups()
    if exchange == "BJ":
        return None
    return f"{exchange.lower()}.{number}"


def to_plutus(code: str) -> str:
    match = re.fullmatch(r"(sh|sz)\.([0-9]{6})", code)
    if match is None:
        raise ValueError(f"无效的沪深 BaoStock 股票代码 {code}")
    exchange, number = match.groups()
    return f"{number}.{exchange.upper()}"


@lru_cache(maxsize=len(INDEXES))
def _load_tensor(index: str) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    if index not in INDEXES:
        raise ValueError(f"未知指数 {index}")
    path = PLUTUS_DATA / index / "tensor"
    dates = pd.DatetimeIndex(pd.to_datetime(np.load(path / "dates.npy"), format="%Y-%m-%d"))
    tickers = np.load(path / "tickers.npy")
    membership = np.load(path / "membership_mask.npy", mmap_mode="r")
    if dates.empty or dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError(f"{index} 的成分日期缺失、无序或重复")
    if membership.shape != (len(dates), len(tickers)) or membership.dtype != np.bool_:
        raise ValueError(f"{index} 的成分矩阵与日期或代码不匹配")
    codes = np.array([to_baostock(ticker) for ticker in tickers], dtype=object)
    keep = pd.notna(codes)
    if not pd.Index(codes[keep]).is_unique:
        raise ValueError(f"{index} 存在重复沪深股票代码")
    stop = dates.searchsorted(MEMBERSHIP_END, side="right")
    if stop == 0:
        raise ValueError(f"{index} 缺少 {MEMBERSHIP_END.date()} 及以前的成分数据")
    return dates[:stop], codes[keep], membership[:stop, keep]


def membership_dates(index: str) -> pd.DatetimeIndex:
    return _load_tensor(index)[0].copy(deep=True)


def load_membership(index: str) -> pd.DataFrame:
    dates, codes, membership = _load_tensor(index)
    rows, cols = np.nonzero(membership)
    return pd.DataFrame({"date": dates.take(rows), "code": codes[cols]})


def universe(date, which: str = "csi800") -> set[str]:
    if which not in UNIVERSES:
        raise ValueError(f"未知股票池 {which}")
    day = pd.Timestamp(date)
    if pd.isna(day):
        raise ValueError("调仓日期缺失")
    if day.tzinfo is not None:
        day = day.tz_localize(None)
    day = day.normalize()
    members = set()
    for index in UNIVERSES[which]:
        dates, codes, membership = _load_tensor(index)
        if not dates[0] <= day <= dates[-1]:
            raise ValueError(f"{day.date()} 超出 {index} 成分日期范围 {dates[0].date()} 至 {dates[-1].date()}")
        row = dates.searchsorted(day, side="right") - 1
        members.update(codes[membership[row]])
    return members
