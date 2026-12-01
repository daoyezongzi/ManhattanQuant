from pathlib import Path
import socket
from time import sleep
from types import SimpleNamespace

import baostock as bs
from baostock.common.contants import BAOSTOCK_PER_PAGE_COUNT, BSERR_RECVSOCK_FAIL
from baostock.util import socketutil
import pandas as pd


FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,isST"
A_SHARE = r"(?:sh\.(?:60\d|688)|sz\.(?:00\d|30[01]))\d{3}"


class _BaoStockSocket(socket.socket):
    def __init__(self, family, sock_type):
        super().__init__(family, sock_type)
        self.settimeout(45)

    def recv(self, bufsize, flags=0):
        data = super().recv(bufsize, flags)
        if not data:
            raise ConnectionError("BaoStock 对端已关闭连接")
        return data


def configure_connection():
    # BaoStock 0.9.4 的接收循环没有处理 EOF，只替换 SDK 内部使用的 socket。
    socketutil.socket = SimpleNamespace(socket=_BaoStockSocket, AF_INET=socket.AF_INET,
                                        SOCK_STREAM=socket.SOCK_STREAM)


def check(result):
    if result.error_code == BSERR_RECVSOCK_FAIL:
        raise ConnectionError(f"BaoStock {result.error_code}: {result.error_msg}")
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock {result.error_code}: {result.error_msg}")


def cached(path: Path, query, *args, **kwargs) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    sleep(0.20)
    result = query(*args, **kwargs)
    check(result)
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    check(result)
    if len(result.data) == BAOSTOCK_PER_PAGE_COUNT:
        raise ConnectionError(f"BaoStock 分页响应不完整: {path.name}")
    frame = pd.DataFrame(rows, columns=result.fields, dtype="string")
    if not frame.empty:
        save(frame, path)
    return frame


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def universe(raw, start, end, codes=None):
    basic = cached(raw / "stock_basic.parquet", bs.query_stock_basic)
    calendar = cached(raw / "calendar.parquet", bs.query_trade_dates, start, end)
    days = calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"]
    if days.empty:
        raise ValueError("所选期间没有交易日")
    # 每年年末及区间首日核对证券名单，短期上市股票由完整基本资料补充。
    snapshots = days.groupby(days.str[:4]).last().tolist()
    seen = set()
    if codes is None:
        for day in dict.fromkeys([days.iloc[0], *snapshots]):
            listing = cached(raw / "listings" / f"{day}.parquet", bs.query_all_stock, day)
            if listing.empty:
                raise ValueError(f"{day} 的证券名单为空")
            seen.update(listing.loc[listing.code.str.fullmatch(A_SHARE), "code"])
    else:
        seen = codes
    for code in sorted(seen.difference(basic.code)):
        record = cached(raw / "basic" / f"{code}.parquet", bs.query_stock_basic, code)
        if record.empty:
            raise ValueError(f"{code} 缺少上市资料")
        basic = pd.concat([basic, record], ignore_index=True)
    matches = basic.code.str.fullmatch(A_SHARE) if codes is None else basic.code.isin(codes)
    eligible = basic[basic.type.eq("1") & matches].copy()
    for col in ["ipoDate", "outDate"]:
        eligible[col] = pd.to_datetime(eligible[col].replace("", pd.NA))
    if eligible.ipoDate.isna().any() or eligible.code.duplicated().any():
        raise ValueError("证券上市日期缺失或证券代码重复")
    return eligible[eligible.ipoDate.le(end) & (eligible.outDate.isna() | eligible.outDate.ge(start))].sort_values("code")


def history(raw, code, start, end, flag, fields=FIELDS):
    return cached(raw / f"adjust_{flag}" / f"{code}.parquet",
                  bs.query_history_k_data_plus, code, fields, start, end,
                  frequency="d", adjustflag=flag)
