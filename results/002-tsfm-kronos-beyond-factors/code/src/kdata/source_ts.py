import os
from time import perf_counter, sleep

import pandas as pd


FIELDS = {
    "daily": "ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
    "adj_factor": "ts_code,trade_date,adj_factor",
    "daily_basic": "ts_code,trade_date,close,turnover_rate,turnover_rate_f,pe,pe_ttm,pb,ps,ps_ttm,total_mv,circ_mv",
    "stk_limit": "ts_code,trade_date,pre_close,up_limit,down_limit",
    "suspend_d": "ts_code,trade_date,suspend_timing,suspend_type",
    "stock_basic": "ts_code,symbol,name,list_status,list_date,delist_date",
    "namechange": "ts_code,name,start_date,end_date,ann_date,change_reason",
    "index_daily": "ts_code,trade_date,close",
}
DAILY_ENDPOINTS = ("daily", "adj_factor", "daily_basic", "stk_limit", "suspend_d")
PAGE_LIMITS = {"daily": 6000, "adj_factor": 6000, "daily_basic": 6000, "stk_limit": 5800}


class TushareError(RuntimeError):
    pass


class EndpointUnavailable(TushareError):
    pass


def save_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


class TushareCache:
    def __init__(self, root):
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(key, None)
        os.environ["NO_PROXY"] = "*"

        import tushare as ts

        self.root = root
        try:
            self.api = ts.pro_api()
        except Exception:
            raise TushareError("无法从本机配置初始化 Tushare Pro") from None
        self.timings = {}

    def get(self, endpoint, key, **params):
        path = self.root / endpoint / f"{key}.parquet"
        if path.is_file():
            return pd.read_parquet(path)
        may_be_empty = endpoint in {"suspend_d", "stock_basic", "namechange"}
        frame = self._fetch(endpoint, key, params, may_be_empty)
        limit = PAGE_LIMITS.get(endpoint)
        if limit and len(frame) >= limit:
            pages = [frame]
            offset = len(frame)
            while len(pages[-1]) >= limit:
                page = self._fetch(endpoint, key, {**params, "limit": limit, "offset": offset}, True)
                if set(page.ts_code) & set(frame.ts_code):
                    raise TushareError(f"Tushare {endpoint}/{key} 分页证券代码重复")
                pages.append(page)
                offset += len(page)
            frame = pd.concat(pages, ignore_index=True)
        save_parquet(frame, path)
        return frame

    def _fetch(self, endpoint, key, params, may_be_empty):
        expected = FIELDS[endpoint].split(",")
        for attempt in range(7):
            sleep(0.3)
            tick = perf_counter()
            try:
                frame = getattr(self.api, endpoint)(fields=FIELDS[endpoint], **params)
            except Exception as error:
                message = str(error)
                if any(word in message for word in ("没有接口访问权限", "没有权限", "无权限", "权限不足")):
                    raise EndpointUnavailable(f"Tushare {endpoint} 接口或当前查询方式不可用") from None
                if any(word in message for word in ("token不对", "token无效", "Token不正确", "无效token")):
                    raise TushareError("Tushare Pro 拒绝本机凭据") from None
                limited = any(word in message for word in ("每分钟最多", "抱歉，您每分钟", "访问频次", "频率限制"))
                reason = "rate-limit" if limited else type(error).__name__
            else:
                if (set(expected).issubset(frame.columns) and (may_be_empty or not frame.empty)
                        and ("trade_date" not in params or frame.trade_date.eq(params["trade_date"]).all())):
                    self.timings.setdefault(endpoint, []).append(perf_counter() - tick)
                    return frame.loc[:, expected]
                reason, limited = "unexpected-response", False
            if attempt == 6:
                raise TushareError(f"Tushare {endpoint}/{key} 重试后仍失败 ({reason})") from None
            delay = 60 if limited else min(600, 2 ** (attempt + 1))
            print(f"retry endpoint={endpoint} key={key} reason={reason} attempt={attempt+1} wait={delay}s", flush=True)
            sleep(delay)
