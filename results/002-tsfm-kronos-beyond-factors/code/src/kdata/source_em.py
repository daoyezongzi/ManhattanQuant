import os
from random import uniform
from time import perf_counter, sleep
from types import FunctionType, SimpleNamespace

import pandas as pd

from .panel import clean_stock


BAR_COLUMNS = {
    "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
    "成交量": "volume", "成交额": "amount", "换手率": "turn", "涨跌幅": "pctChg",
}
VALUE_COLUMNS = {"PE(TTM)": "peTTM", "市净率": "pbMRQ", "市销率": "psTTM", "流通市值": "float_mcap"}
PRICES = ["open", "high", "low", "close", "preclose"]


def save_em(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def _bind_transport(function, **bindings):
    return FunctionType(function.__code__, function.__globals__ | bindings, function.__name__, function.__defaults__)


class _NoValuationData(Exception):
    pass


class EastmoneyCache:
    def __init__(self, root, start, end):
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(key, None)
        os.environ["NO_PROXY"] = "*"

        import akshare as ak
        import requests
        from akshare.request import APIError, DataParsingError, NetworkError, RateLimitError, make_request_with_retry_json

        self.session = requests.Session()
        self.session.trust_env = False

        # AkShare 1.18.64 的估值接口会自行重试。统一由缓存器控制请求间隔和退避。
        transport = SimpleNamespace(get=self.request)
        valuation_request = _bind_transport(make_request_with_retry_json, requests=transport)

        def valuation_json(url, **kwargs):
            payload = valuation_request(url, max_retries=1, **kwargs)
            result = payload["result"]
            if result is None or not result["data"]:
                raise _NoValuationData
            return payload

        self.valuation = _bind_transport(ak.stock_value_em, make_request_with_retry_json=valuation_json)
        self.transient_errors = (requests.RequestException, APIError, DataParsingError, NetworkError, RateLimitError)
        self.rate_limit = RateLimitError
        self.ssl_error = requests.exceptions.SSLError
        self.root = root
        self.start = pd.Timestamp(start)
        self.end = pd.Timestamp(end)
        self.timings = {}

    def request(self, url, **kwargs):
        sleep(1.0 + uniform(0.05, 0.35))
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = 20
        response = self.session.get(url, **kwargs)
        if response.status_code == 429:
            raise self.rate_limit(f"HTTP 429: {response.url}")
        response.raise_for_status()
        return response

    def get(self, kind, symbol):
        path = self.root / kind / f"{symbol}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        delay = 0
        for attempt in range(5):
            if delay:
                sleep(delay)
            tick = perf_counter()
            try:
                frame = self._fetch(kind, symbol)
            except self.transient_errors as error:
                if attempt == 4:
                    raise
                details = str(error)
                disconnected = "RemoteDisconnected" in details or "Remote end closed connection" in details
                limited = isinstance(error, (self.rate_limit, self.ssl_error)) or disconnected or "SSLError" in details
                delay = min(600, max(delay * 2, 300 if limited else 1))
                print(f"retry kind={kind} symbol={symbol} attempt={attempt + 1} delay={delay:g}s {error}", flush=True)
                continue
            elapsed = perf_counter() - tick
            self.timings.setdefault(kind, []).append(elapsed)
            save_em(frame, path)
            return frame

    def _fetch(self, kind, symbol):
        if kind != "valuation":
            raise ValueError(kind)
        try:
            return self.valuation(symbol=symbol)
        except _NoValuationData:
            return pd.DataFrame(columns=["数据日期", *VALUE_COLUMNS])


def _bars(response, meta, calendar):
    frame = response.rename(columns=BAR_COLUMNS).set_index(pd.to_datetime(response["日期"]))
    frame.index.name = "date"
    frame = frame.sort_index()
    if not frame.index.is_unique or not frame.index.isin(calendar).all():
        raise ValueError(f"{meta.code} 行情日期重复或不在交易日历中")
    frame["preclose"] = (frame.close - frame["涨跌额"]).round(2).fillna(frame.close.shift())
    return frame


def clean_em_stock(raw, qfq, values, meta, calendar, st_history=None):
    raw = _bars(raw, meta, calendar)
    qfq = _bars(qfq, meta, calendar)
    if not raw.index.equals(qfq.index):
        raise ValueError(f"{meta.code} 的两种行情日期不一致")
    raw["volume"] *= 100
    return clean_daily_bars(raw, qfq, values, meta, calendar, st_history)


def align_valuation(values, calendar, active):
    if values.empty:
        return pd.DataFrame(index=active, columns=list(VALUE_COLUMNS.values()), dtype=float)
    valuation = values.rename(columns=VALUE_COLUMNS).set_index(pd.to_datetime(values["数据日期"]))
    observed = valuation[list(VALUE_COLUMNS.values())].sort_index()
    observed = observed.loc[observed.index.isin(calendar)]
    valuation = observed.reindex(active)
    ratios = ["peTTM", "pbMRQ", "psTTM"]
    valuation[ratios] = observed[ratios].reindex(calendar, method="ffill", limit=5).reindex(active)
    return valuation


def clean_daily_bars(raw, qfq, values, meta, calendar, st_history):
    active = calendar[(calendar >= max(raw.index[0], meta.ipoDate)) & (calendar <= raw.index[-1])].rename(None)
    if pd.notna(meta.outDate):
        active = active[active <= meta.outDate]
    if not raw.index.isin(active).all():
        raise ValueError(f"{meta.code} 行情超出上市日期范围")
    suspended = ~active.isin(raw.index)
    raw = raw.reindex(active)
    qfq = qfq.reindex(active)
    for frame in (raw, qfq):
        last_close = frame.close.ffill()
        for field in PRICES:
            frame[field] = frame[field].mask(suspended, last_close)
    for field in ("volume", "amount", "turn", "pctChg"):
        raw[field] = raw[field].mask(suspended, 0)
    raw["tradestatus"] = (~suspended).astype(float)
    raw["isST"] = 0.
    if st_history is not None:
        raw["isST"] = st_history.reindex(active).fillna(False).astype(float)

    valuation = align_valuation(values, calendar, active)
    for field in ("peTTM", "pbMRQ", "psTTM"):
        raw[field] = valuation[field]
    raw_fields = PRICES + ["volume", "amount", "turn", "tradestatus", "pctChg", "peTTM", "pbMRQ", "psTTM", "isST"]
    for frame in (raw, qfq):
        frame["code"] = pd.Series(meta.code, index=active, dtype="string")
        frame["date"] = active
    frame = clean_stock(raw[["date", "code", *raw_fields]], qfq[["date", "code", *PRICES]], meta)
    frame["float_mcap_20d"] = valuation.float_mcap.rolling(20, min_periods=1).mean().to_numpy()
    return frame
