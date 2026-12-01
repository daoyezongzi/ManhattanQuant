from contextlib import ExitStack
import json
from time import perf_counter

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from download_ts import (CLEAN, LEGACY, RAW, REFERENCE, RENAME_DAY, RENAME_NEW, RENAME_OLD,
                         calendar_dates, panel_code, read_codes, ts_code)
from kdata.panel_ts import BASIC_FIELDS, DAILY_FIELDS, build_st_history, clean_ts_stock
from kdata.source_ts import save_parquet
from validate_ts import validate


def load_metadata(codes):
    raw = pd.concat([pd.read_parquet(RAW / "stock_basic" / f"{status}.parquet")
                     for status in ("L", "D", "P")], ignore_index=True)
    raw = raw.loc[raw.ts_code.isin({ts_code(code) for code in codes})].copy()
    raw["code"] = raw.ts_code.map(panel_code)
    missing = codes - set(raw.code)
    if missing:
        raise ValueError(f"Tushare 缺少上市资料 {' '.join(sorted(missing))}")
    raw["ipoDate"] = pd.to_datetime(raw.list_date, format="%Y%m%d")
    raw["outDate"] = pd.to_datetime(raw.delist_date, format="%Y%m%d")
    raw["code_name"] = raw.name.astype("string")
    raw["type"] = pd.Series("1", index=raw.index, dtype="string")
    raw["status"] = raw.list_status.ne("D").astype(int).astype("string")
    industry = pd.read_parquet(LEGACY / "industry.parquet").drop(columns="code_name")
    industry["industry"] = industry.industry.replace("", pd.NA)
    return raw[["code", "code_name", "ipoDate", "outDate", "type", "status"]].merge(
        industry, on="code", how="left", validate="one_to_one").sort_values("code").reset_index(drop=True)


def read_daily(endpoint, dates, symbols, fields):
    paths = [RAW / endpoint / f"{day}.parquet" for day in dates.strftime("%Y%m%d")]
    dataset = ds.dataset(paths, format="parquet")
    table = dataset.to_table(columns=["ts_code", "trade_date", *fields], filter=ds.field("ts_code").isin(sorted(symbols)))
    frame = table.to_pandas(split_blocks=True, self_destruct=True)
    alias = frame.ts_code.isin([RENAME_NEW, RENAME_OLD])
    if alias.any():
        rename = frame.loc[alias].copy()
        rename["preferred"] = rename.ts_code.eq(RENAME_NEW)
        rename = rename.sort_values("preferred", ascending=False, kind="stable").drop_duplicates("trade_date")
        rename["original_code"] = rename.ts_code
        rename["ts_code"] = RENAME_NEW
        frame = pd.concat([frame.loc[~alias], rename.drop(columns="preferred")], ignore_index=True)
    if frame.duplicated(["ts_code", "trade_date"]).any():
        raise ValueError(f"{endpoint} 中存在重复证券与交易日")
    return frame.groupby("ts_code", sort=False)


def get_stock(groups, code):
    return groups.get_group(code) if code in groups.indices else pd.DataFrame()


def audit_rename(daily, factors):
    if daily.empty:
        return None
    before = daily.loc[daily.trade_date.lt(RENAME_DAY)].sort_values("trade_date")
    after = daily.loc[daily.trade_date.ge(RENAME_DAY)].sort_values("trade_date")
    report = {"before_rows": len(before), "after_rows": len(after),
              "predecessor_only_rows": int(daily.original_code.eq(RENAME_OLD).sum())}
    if not before.empty and not after.empty:
        previous, following = before.iloc[-1], after.iloc[0]
        by_date = factors.set_index("trade_date").adj_factor
        report.update(previous=previous.trade_date, following=following.trade_date,
                      previous_factor=float(by_date.at[previous.trade_date]),
                      following_factor=float(by_date.at[following.trade_date]),
                      previous_close=float(previous.close), following_preclose=float(following.pre_close))
    return report


def index_market(dates):
    market = pd.DataFrame(index=dates)
    sources = {}
    for name, symbol in (("csi300", "000300.SH"), ("csi500", "000905.SH"), ("sse", "000001.SH")):
        path = RAW / "index_daily" / f"{symbol}.parquet"
        if path.is_file():
            frame = pd.read_parquet(path)
            close = pd.Series(frame.close.to_numpy(dtype=float), index=pd.to_datetime(frame.trade_date, format="%Y%m%d"))
            market[f"{name}_close"] = close.reindex(dates)
            if market[f"{name}_close"].isna().any():
                raise ValueError(f"{symbol} 指数行情未覆盖全部交易日")
            market[f"{name}_ret"] = market[f"{name}_close"].pct_change(fill_method=None)
            sources[name] = "tushare"
        else:
            previous = pd.read_parquet(REFERENCE.with_name("market_t1_reference.parquet")).set_index("date")
            market[[f"{name}_close", f"{name}_ret"]] = previous[[f"{name}_close", f"{name}_ret"]].reindex(dates)
            if market[f"{name}_close"].isna().any():
                raise ValueError(f"{symbol} 指数缓存未覆盖全部交易日")
            sources[name] = "t1_cache"
    return market, sources


def write_panels(metadata, dates, base, market):
    symbols = set(metadata.code.map(ts_code)) | {RENAME_OLD}
    series = [read_daily(endpoint, dates, symbols, fields) for endpoint, fields in
              [("daily", list(DAILY_FIELDS)), ("adj_factor", ["adj_factor"]), ("daily_basic", list(BASIC_FIELDS))]]
    changes = pd.read_parquet(RAW / "namechange" / "union.parquet")
    changes["ts_code"] = changes.ts_code.replace(RENAME_OLD, RENAME_NEW)
    names = changes.groupby("ts_code", sort=False)
    suffixes = ("", "_csi800")
    volumes = {suffix: pd.Series(0, index=dates, dtype="int64") for suffix in suffixes}
    totals = {suffix: pd.Series(0., index=dates) for suffix in suffixes}
    paths = {suffix: CLEAN / f"panel_daily{suffix}.partial" for suffix in suffixes}
    schema = pq.read_schema(REFERENCE)
    records = []
    rename = None
    with ExitStack() as stack:
        writers = {suffix: stack.enter_context(pq.ParquetWriter(path, schema)) for suffix, path in paths.items()}
        for i, meta in enumerate(metadata.itertuples(index=False), 1):
            code = ts_code(meta.code)
            daily, factors, basic = [get_stock(group, code) for group in series]
            st_history = build_st_history(get_stock(names, code), dates)
            if code == RENAME_NEW:
                rename = audit_rename(daily, factors)
            frame = clean_ts_stock(daily, factors, basic, meta, dates, st_history)
            if frame.empty:
                records.append((meta.code, meta.outDate, 0, None, None, 0, 0))
                continue
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if not table.schema.equals(schema):
                raise ValueError(f"{meta.code} 面板字段或类型与 T1 不一致")
            returns = frame.set_index("date").ret.dropna()
            for suffix in suffixes if meta.code in base else ("",):
                writers[suffix].write_table(table)
                totals[suffix].loc[returns.index] += returns
                volumes[suffix].loc[returns.index] += 1
            known_st = st_history.reindex(pd.DatetimeIndex(frame.date)).notna().sum()
            records.append((meta.code, meta.outDate, len(frame), frame.date.min(), frame.date.max(),
                            int(frame.suspended.sum()), int(known_st)))
            if i % 200 == 0 or i == len(metadata):
                print(f"build stocks={i}/{len(metadata)}", flush=True)
    audit = pd.DataFrame(records, columns=["code", "outDate", "rows", "first", "last", "suspended", "known_st"])
    markets = {suffix: market.assign(equal_weight_ret=totals[suffix].div(volumes[suffix].where(volumes[suffix].gt(0))),
                                      equal_weight_count=volumes[suffix]).reset_index() for suffix in suffixes}
    return paths, markets, audit, rename


def build():
    tick = perf_counter()
    code_paths = {"": CLEAN / "csi1800_codes.txt", "_csi800": CLEAN / "csi800_codes.txt"}
    codes, base = [read_codes(code_paths[suffix]) for suffix in ("", "_csi800")]
    if not base <= codes:
        raise ValueError("中证 800 代码清单未包含于中证 1800 并集")
    dates = calendar_dates()
    metadata = load_metadata(codes)
    market, index_sources = index_market(dates)
    paths, markets, audit, rename = write_panels(metadata, dates, base, market)
    for suffix, requested in (("_csi800", base), ("", codes)):
        target = CLEAN / f"panel_daily{suffix}.parquet"
        report = validate(paths[suffix], code_paths[suffix], REFERENCE)
        report["output"] = target.name
        report["index_sources"] = index_sources
        report["rename"] = rename
        selected_audit = audit.loc[audit.code.isin(requested)]
        report["known_st_rows"] = int(selected_audit.known_st.sum())
        path = RAW / f"validation{suffix}.json"
        part = path.with_suffix(".partial")
        part.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        save_parquet(markets[suffix], CLEAN / f"market_daily{suffix}.parquet")
        save_parquet(metadata.loc[metadata.code.isin(requested)], CLEAN / f"selected_universe{suffix}.parquet")
        save_parquet(selected_audit, RAW / f"coverage{suffix}.parquet")
        paths[suffix].replace(target)
        part.replace(path)
        print(f"validated panel={target.name} codes={int(selected_audit.rows.gt(0).sum())} rows={selected_audit.rows.sum()}", flush=True)
    print(f"build and validation seconds={perf_counter()-tick:.2f}", flush=True)


if __name__ == "__main__":
    build()
