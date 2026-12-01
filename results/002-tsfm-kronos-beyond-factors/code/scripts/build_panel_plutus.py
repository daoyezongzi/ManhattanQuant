from contextlib import ExitStack
from pathlib import Path
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
sys.path.insert(0, str(ROOT / "src"))

from kdata.panel_ts import build_st_history
from kdata.source_plutus import (clean_plutus_stock, dataset_path, read_calendar, read_daily, read_index_market,
                                 to_panel_code, to_plutus_ticker)


START, END = "2021-01-04", "2026-10-30"
SUFFIXES = ("", "_csi800")
INDUSTRY_COLUMNS = ["code", "industry", "industryClassification", "updateDate"]


def load_metadata(dataset, codes):
    securities = pd.read_parquet(dataset / "reference" / "securities.parquet",
                                 columns=["ticker", "list_date", "delist_date"])
    securities = securities.loc[securities.ticker.isin({to_plutus_ticker(code) for code in codes})].copy()
    securities["code"] = securities.ticker.map(to_panel_code)
    missing = codes - set(securities.code)
    if missing:
        raise ValueError(f"Plutus 缺少上市资料 {' '.join(sorted(missing))}")
    securities = securities.rename(columns={"list_date": "ipoDate", "delist_date": "outDate"})
    industry = pd.read_parquet(CLEAN / "selected_universe.parquet", columns=INDUSTRY_COLUMNS)
    return securities.merge(industry, on="code", how="left", validate="one_to_one").sort_values("code")


def build():
    dataset = dataset_path()
    codes, base = [set((CLEAN / f"{universe}_codes.txt").read_text(encoding="utf-8-sig").split())
                   for universe in ("csi1800", "csi800")]
    if not base <= codes:
        raise ValueError("中证 800 代码清单未包含于中证 1800 并集")
    panels = {suffix: CLEAN / f"panel_daily{suffix}_plutus.parquet" for suffix in SUFFIXES}
    markets = {suffix: CLEAN / f"market_daily{suffix}_plutus.parquet" for suffix in SUFFIXES}
    for path in (*panels.values(), *markets.values()):
        if path.exists():
            raise FileExistsError(path)

    dates = read_calendar(dataset, START, END)
    metadata = load_metadata(dataset, codes)
    market = read_index_market(dataset, dates)
    daily = read_daily(dataset, START, END, codes).groupby("ticker", sort=False)
    names = pd.read_parquet(dataset / "reference" / "namechange.parquet")
    names["code"] = names.ticker.map(to_panel_code)
    names = names.groupby("code", sort=False)
    totals = {suffix: pd.Series(0., index=dates) for suffix in SUFFIXES}
    counts = {suffix: pd.Series(0, index=dates, dtype="int64") for suffix in SUFFIXES}
    sizes = dict.fromkeys(SUFFIXES, 0)
    schema = pq.read_schema(CLEAN / "panel_daily.parquet")

    with ExitStack() as stack:
        streams = {suffix: stack.enter_context(path.open("xb")) for suffix, path in panels.items()}
        writers = {suffix: stack.enter_context(pq.ParquetWriter(stream, schema, compression="zstd"))
                   for suffix, stream in streams.items()}
        for i, meta in enumerate(metadata.itertuples(index=False), 1):
            if meta.ticker not in daily.indices:
                raise ValueError(f"Plutus 缺少 {meta.ticker} 日线")
            changes = names.get_group(meta.code) if meta.code in names.indices else pd.DataFrame()
            history = build_st_history(changes, dates)
            frame = clean_plutus_stock(daily.get_group(meta.ticker), meta, dates, history)
            if frame.empty:
                raise ValueError(f"Plutus 缺少 {meta.ticker} 的成交日")
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if not table.schema.equals(schema):
                raise ValueError(f"{meta.code} 面板字段或类型与 T1 不一致")
            returns = frame.set_index("date").ret.dropna()
            for suffix in SUFFIXES if meta.code in base else ("",):
                writers[suffix].write_table(table)
                totals[suffix].loc[returns.index] += returns
                counts[suffix].loc[returns.index] += 1
                sizes[suffix] += len(frame)
            if i % 200 == 0 or i == len(metadata):
                print(f"Plutus stocks={i}/{len(metadata)}", flush=True)

    for suffix, path in markets.items():
        frame = market.assign(equal_weight_ret=totals[suffix].div(counts[suffix].where(counts[suffix].gt(0))),
                              equal_weight_count=counts[suffix]).reset_index()
        with path.open("xb") as stream:
            frame.to_parquet(stream, index=False, compression="zstd")
        print(f"{panels[suffix].name}: {sizes[suffix]:,} rows; {path.name}: {len(frame):,} sessions", flush=True)


if __name__ == "__main__":
    build()
