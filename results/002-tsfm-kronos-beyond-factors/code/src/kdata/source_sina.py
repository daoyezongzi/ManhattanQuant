from time import perf_counter, sleep
from types import SimpleNamespace

import pandas as pd

from .source_em import _bind_transport, clean_daily_bars, save_em


class _MissingBars(ValueError):
    pass


class SinaCache:
    def __init__(self, root, client):
        import akshare as ak
        from akshare.utils import demjson
        from requests import HTTPError

        self.client = client
        self.root = root
        self.http_error = HTTPError
        self.demjson = demjson
        self.timings = {}
        self.responses = {}
        transport = SimpleNamespace(get=self._request)
        self.sina = _bind_transport(ak.stock_zh_a_daily, requests=transport)
        start_year = ak.stock_zh_a_hist_tx.__globals__["get_tx_start_year"]
        start_year = _bind_transport(start_year, requests=transport)
        self.tencent = _bind_transport(ak.stock_zh_a_hist_tx, requests=transport, get_tx_start_year=start_year)

    def _request(self, url, **kwargs):
        key = (url, tuple(sorted(kwargs.get("params", {}).items())))
        if key not in self.responses:
            self.responses[key] = self.client.request(url, **kwargs)
        return self.responses[key]

    def _fetch(self, provider, symbol, kind):
        adjust = "qfq" if kind == "qfq" else ""
        function = self.sina if provider == "sina" else self.tencent
        date_format = "%Y%m%d" if provider == "sina" else "%Y-%m-%d"
        for attempt in range(5):
            try:
                frame = function(symbol=symbol, start_date=self.client.start.strftime(date_format),
                                 end_date=self.client.end.strftime(date_format), adjust=adjust)
                if frame.empty:
                    raise _MissingBars(f"{provider} {symbol} {kind} 返回空行情")
                if provider == "tencent" and kind == "raw":
                    frame = self._tencent_activity(frame, symbol)
                return frame
            except self.http_error as error:
                if error.response is not None and error.response.status_code == 404:
                    raise _MissingBars(f"{provider} {symbol} {kind} HTTP 404") from error
                failure = error
            except (KeyError, IndexError, TypeError, ValueError, self.demjson.JSONDecodeError) as error:
                raise _MissingBars(f"{provider} {symbol} {kind}: {type(error).__name__} {error}") from error
            except self.client.transient_errors as error:
                failure = error
            if attempt == 4:
                raise failure
            detail = str(failure)
            restricted = isinstance(failure, (self.client.rate_limit, self.client.ssl_error)) or "RemoteDisconnected" in detail
            delay = min(600, (60 if restricted else 2) * 2 ** attempt)
            print(f"retry source={provider} symbol={symbol} kind={kind} delay={delay}s {detail}", flush=True)
            sleep(delay)

    def _tencent_activity(self, frame, symbol):
        activity = []
        for (url, params), response in self.responses.items():
            if not url.endswith("/newfqkline/get") or not dict(params)["param"].endswith(","):
                continue
            text = response.text
            data = self.demjson.decode(text[text.find("={") + 1 :])["data"][symbol]
            bars = next((data[key] for key in ("day", "hfqday", "qfqday") if key in data), [])
            activity.extend((row[0], row[7], row[8]) for row in bars if len(row) >= 9)
        supplemental = pd.DataFrame(activity, columns=["date", "turnover", "amount"]).drop_duplicates("date")
        supplemental["date"] = pd.to_datetime(supplemental.date).dt.date
        supplemental["turnover"] = pd.to_numeric(supplemental.turnover, errors="coerce") / 100
        supplemental["amount"] = pd.to_numeric(supplemental.amount, errors="coerce") * 10000
        frame = frame.rename(columns={"amount": "volume"})
        frame["volume"] *= 1 if symbol.startswith(("sh688", "sh689")) else 100
        return frame.merge(supplemental, on="date", how="left", validate="one_to_one")

    def get(self, code):
        symbol = code[3:]
        marker = self.root / "source" / f"{symbol}.parquet"
        if marker.exists():
            return pd.read_parquet(marker).source.iloc[0]

        selected = "missing"
        for provider in ("sina", "tencent"):
            self.responses.clear()
            tick = perf_counter()
            try:
                for kind in ("raw", "qfq"):
                    path = self.root / kind / f"{symbol}.parquet"
                    frame = pd.read_parquet(path) if path.is_file() else None
                    if frame is None or frame.attrs.get("source") != provider:
                        frame = self._fetch(provider, code.replace(".", ""), kind)
                        frame.attrs["source"] = provider
                        save_em(frame, path)
            except (_MissingBars, *self.client.transient_errors) as error:
                print(f"unavailable source={provider} code={code}: {error}", flush=True)
                continue
            self.timings.setdefault(provider, []).append(perf_counter() - tick)
            selected = provider
            break
        if selected == "missing":
            for kind in ("raw", "qfq"):
                save_em(pd.DataFrame(), self.root / kind / f"{symbol}.parquet")
        save_em(pd.DataFrame({"source": [selected]}), marker)
        self.responses.clear()
        return selected


def clean_sina_stock(raw, qfq, values, meta, calendar, st_history=None):
    raw = raw.set_index(pd.to_datetime(raw["date"])).sort_index()
    qfq = qfq.set_index(pd.to_datetime(qfq["date"])).sort_index()
    for frame in (raw, qfq):
        if not frame.index.is_unique:
            raise ValueError(f"{meta.code} 行情日期重复")
    raw = raw.loc[raw.index.isin(calendar) & (raw.index >= meta.ipoDate)].copy()
    if pd.notna(meta.outDate):
        raw = raw.loc[raw.index <= meta.outDate].copy()
    if raw.empty:
        return pd.DataFrame()
    qfq = qfq.reindex(raw.index)
    qfq["preclose"] = qfq.close.shift()
    raw["preclose"] = raw.close * qfq.preclose.div(qfq.close.where(qfq.close.ne(0)))
    raw["pctChg"] = (raw.close.div(raw.preclose.where(raw.preclose.ne(0))) - 1) * 100
    if "volume" not in raw:
        # AkShare 1.18.64 的腾讯 amount 列实际是成交量。
        multiplier = 1 if meta.code.startswith(("sh.688", "sh.689")) else 100
        raw["volume"] = raw["amount"] * multiplier
        raw["amount"] = float("nan")
        raw["turnover"] = float("nan")
    raw["turn"] = raw.turnover * 100
    return clean_daily_bars(raw, qfq, values, meta, calendar, st_history)
