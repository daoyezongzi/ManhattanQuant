import argparse
from contextlib import ExitStack
from datetime import date
from pathlib import Path
import re
import sys
from time import perf_counter, sleep

import baostock as bs
from baostock.common import context
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kdata.panel import clean_stock
from kdata.source import cached, check, configure_connection, history, save, universe


def sample(stocks, limit):
    if limit is None or limit >= len(stocks):
        return stocks
    retired = stocks[stocks.outDate.notna()]
    pool = stocks[stocks.outDate.isna()]
    n_retired = min(len(retired), max(1, round(limit * len(retired) / len(stocks))))
    n_retired = max(n_retired, limit - len(pool))
    parts = []
    for group, count in [(retired, n_retired), (pool, limit - n_retired)]:
        if count:
            parts.append(group.iloc[np.linspace(0, len(group) - 1, count, dtype=int)])
    return pd.concat(parts).sort_values("code")


def read_codes(path):
    codes = path.read_text(encoding="utf-8-sig").split()
    if not codes or any(not re.fullmatch(r"(?:sh|sz)\.[0-9]{6}", code) for code in codes):
        raise ValueError(f"{path} 必须包含有效的沪深 A 股代码")
    return set(codes)


def run(start, end, limit, codes=None):
    raw = ROOT / "data" / "raw" / f"{start}_{end}"
    clean = ROOT / "data" / "clean"
    clean.mkdir(parents=True, exist_ok=True)
    stocks = universe(raw, start, end, codes)
    sector = cached(raw / "industry.parquet", bs.query_stock_industry)
    sector["industry"] = sector.industry.replace("", pd.NA)
    stocks = stocks.merge(sector[["code", "industry", "industryClassification", "updateDate"]],
                          on="code", how="left", validate="one_to_one")
    if codes is None:
        save(stocks, raw / "universe.parquet")
        selected = sample(stocks, limit)
    else:
        missing = sorted(codes.difference(stocks.code))
        if missing:
            raise ValueError(f"缺少请求区间内的上市资料: {', '.join(missing)}")
        selected = stocks
    print(f"universe={len(stocks)} selected={len(selected)}", flush=True)
    market = {}
    for name, code in [("csi300", "sh.000300"), ("csi500", "sh.000905"), ("sse", "sh.000001")]:
        index = history(raw, code, start, end, "3", "date,code,close")
        close = pd.to_numeric(index.set_index(pd.to_datetime(index.date)).close).sort_index()
        if close.empty or not close.index.is_unique:
            raise ValueError(f"{code} 的指数行情为空或日期重复")
        market[f"{name}_close"] = close
        market[f"{name}_ret"] = close.pct_change(fill_method=None)
    market = pd.DataFrame(market)
    calendar = pd.read_parquet(raw / "calendar.parquet")
    dates = pd.DatetimeIndex(calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"])
    if not market.index.equals(dates) or market.filter(like="_close").isna().any().any():
        raise ValueError("指数行情未覆盖请求区间的全部交易日")
    totals = pd.Series(0., index=market.index)
    counts = pd.Series(0, index=market.index)
    temporary = clean / "panel_daily.partial"
    tick = perf_counter()
    rows = 0
    with ExitStack() as stack:
        writer = None
        for i, meta in enumerate(selected.itertuples(index=False), 1):
            active_days = dates[dates >= meta.ipoDate]
            if pd.notna(meta.outDate):
                active_days = active_days[active_days <= meta.outDate]
            if active_days.empty:
                continue
            raw_prices = history(raw, meta.code, start, end, "3")
            qfq = history(raw, meta.code, start, end, "2")
            frame = clean_stock(raw_prices, qfq, meta)
            if frame.empty:
                raise ValueError(f"{meta.code} 上市期间缺少日行情")
            if not frame.code.eq(meta.code).all() or not frame.date.isin(active_days).all():
                raise ValueError(f"{meta.code} 的代码或日期不符合请求范围")
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = stack.enter_context(pq.ParquetWriter(temporary, table.schema))
            writer.write_table(table)
            rows += len(frame)
            ret = frame.set_index("date").ret.dropna()
            totals.loc[ret.index] += ret
            counts.loc[ret.index] += 1
            if i % 10 == 0 or i == len(selected):
                print(f"codes={i}/{len(selected)} rows={rows} stock_seconds={perf_counter()-tick:.2f}", flush=True)
        if writer is None:
            raise ValueError("所选证券均无日行情")
    market["equal_weight_ret"] = totals.div(counts.where(counts.gt(0)))
    market["equal_weight_count"] = counts
    save(market.rename_axis("date").reset_index(), clean / "market_daily.parquet")
    save(selected, clean / "selected_universe.parquet")
    temporary.replace(clean / "panel_daily.parquet")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 10, 31))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--codes-limit", type=int)
    selection.add_argument("--codes-file", type=Path, help="每行一个 BaoStock 代码，路径相对于项目根目录")
    args = parser.parse_args()
    if args.end < args.start or (args.codes_limit is not None and args.codes_limit < 1):
        parser.error("日期区间无效或样本数量小于 1")
    codes = read_codes(ROOT / args.codes_file) if args.codes_file else None
    configure_connection()
    tick = perf_counter()
    try:
        for attempt in range(1, 4):
            try:
                check(bs.login())
                run(args.start.isoformat(), args.end.isoformat(), args.codes_limit, codes)
                bs.logout()
                break
            except ConnectionError as error:
                print(f"attempt={attempt}: {error}", flush=True)
                if attempt == 3:
                    raise
            finally:
                connection = getattr(context, "default_socket", None)
                if connection is not None:
                    connection.close()
            sleep(5 * attempt)
    finally:
        print(f"total_seconds={perf_counter()-tick:.2f}", flush=True)


if __name__ == "__main__":
    main()
