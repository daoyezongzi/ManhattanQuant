import argparse
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kdata.source_ts import DAILY_ENDPOINTS, EndpointUnavailable, TushareCache, save_parquet


START, END = "2021-01-01", "2026-10-31"
RAW = ROOT / "data" / "raw_ts"
LEGACY = ROOT / "data" / "raw" / f"{START}_{END}"
CLEAN = ROOT / "data" / "clean"
REFERENCE = ROOT / "data" / "raw_em" / "panel_t1_reference.parquet"
RENAME_NEW, RENAME_OLD = "302132.SZ", "300114.SZ"
RENAME_DAY = "20250217"


def calendar_dates():
    calendar = pd.read_parquet(LEGACY / "calendar.parquet")
    days = calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"]
    return pd.DatetimeIndex(days, name="date")


def ts_code(code):
    exchange, symbol = code.split(".")
    return f"{symbol}.{exchange.upper()}"


def canonical_ts_code(code):
    return RENAME_NEW if code == RENAME_OLD else code


def panel_code(code):
    symbol, exchange = canonical_ts_code(code).split(".")
    return f"{exchange.lower()}.{symbol}"


def read_codes(path):
    return set(path.read_text(encoding="utf-8-sig").split())


def download_names(cache, codes):
    target = RAW / "namechange" / "union.parquet"
    if target.is_file():
        return
    shards = []
    seen = set()
    try:
        for offset in range(0, 100000, 1000):
            page = cache.get("namechange", f"bulk_{offset:06d}", limit=1000, offset=offset)
            if page.empty:
                break
            keys = set(page.fillna("").itertuples(index=False, name=None))
            if not keys - seen:
                raise EndpointUnavailable("namechange 批量查询未能按 offset 分页")
            shards.append(page)
            seen.update(keys)
            if len(page) < 1000:
                break
        if not shards:
            raise EndpointUnavailable("namechange 批量查询返回空表")
        for code in sorted(codes):
            path = RAW / "namechange" / f"{code}.parquet"
            if path.is_file():
                shards.append(pd.read_parquet(path))
    except EndpointUnavailable as error:
        print(f"namechange 批量查询不可用，按代码查询：{error}", flush=True)
        shards = []
        for i, code in enumerate(sorted(codes), 1):
            shards.append(cache.get("namechange", code, ts_code=code))
            if i % 50 == 0 or i == len(codes):
                print(f"namechange codes={i}/{len(codes)}", flush=True)
    frame = pd.concat(shards, ignore_index=True).drop_duplicates()
    frame = frame.loc[frame.ts_code.isin(codes)]
    save_parquet(frame, target)
    print(f"namechange rows={len(frame)} codes={frame.ts_code.nunique()}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    tick = perf_counter()
    cache = TushareCache(RAW)
    days = calendar_dates().strftime("%Y%m%d").tolist()
    for i, day in enumerate(days, 1):
        for endpoint in DAILY_ENDPOINTS:
            cache.get(endpoint, day, trade_date=day)
        if i == 3:
            for status in ("L", "D", "P"):
                cache.get("stock_basic", status, list_status=status)
            codes = {ts_code(code) for code in read_codes(CLEAN / "csi1800_codes.txt")}
            download_names(cache, codes | {RENAME_OLD})
        if i in {1, 3, 5} or i % 20 == 0 or i == len(days):
            print(f"download dates={i}/{len(days)} latest={day} seconds={perf_counter()-tick:.2f}", flush=True)
    for index in ("000300.SH", "000905.SH", "000001.SH"):
        try:
            cache.get("index_daily", index, ts_code=index, start_date=START.replace("-", ""), end_date=END.replace("-", ""))
        except EndpointUnavailable as error:
            print(error, flush=True)
            break
    for endpoint, samples in cache.timings.items():
        print(f"endpoint={endpoint} requests={len(samples)} total={sum(samples):.2f} mean={sum(samples)/len(samples):.3f}", flush=True)
    print(f"download seconds={perf_counter()-tick:.2f}", flush=True)
    if not args.download_only:
        from build_ts_panel import build

        build()


if __name__ == "__main__":
    main()
