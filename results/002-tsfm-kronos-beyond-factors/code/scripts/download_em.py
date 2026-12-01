import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
import sys
from time import perf_counter

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kdata.panel import clean_stock
from kdata.source_em import EastmoneyCache, align_valuation, save_em
from kdata.source_sina import SinaCache, clean_sina_stock
from validate_em import validate


START, END = "2021-01-01", "2026-10-31"
LEGACY = ROOT / "data" / "raw" / f"{START}_{END}"
RAW = ROOT / "data" / "raw_em"
QUOTES = ROOT / "data" / "raw_sina"
CLEAN = ROOT / "data" / "clean"
ST_PREFIX = r"^S?\*?ST"


def read_codes(path):
    codes = path.read_text(encoding="utf-8-sig").split()
    if not codes or any(not re.fullmatch(r"(?:sh|sz)\.[0-9]{6}", code) for code in codes):
        raise ValueError(f"{path} 必须包含有效的沪深股票代码")
    if len({code[3:] for code in codes}) != len(set(codes)):
        raise ValueError(f"{path} 存在跨交易所重复的六位股票代码")
    return set(codes)


def load_inputs():
    basic = pd.read_parquet(LEGACY / "stock_basic.parquet")
    basic = basic[basic.type.eq("1")].copy()
    for column in ("ipoDate", "outDate"):
        basic[column] = pd.to_datetime(basic[column].replace("", pd.NA))
    industry = pd.read_parquet(LEGACY / "industry.parquet").drop(columns="code_name")
    industry["industry"] = industry.industry.replace("", pd.NA)
    metadata = basic.merge(industry, on="code", how="left", validate="one_to_one").set_index("code", drop=False)
    calendar = pd.read_parquet(LEGACY / "calendar.parquet")
    dates = pd.DatetimeIndex(calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"], name="date")
    return metadata, dates


def download(cache, quotes, codes):
    tick = perf_counter()
    for number, code in enumerate(sorted(codes), 1):
        quotes.get(code)
        cache.get("valuation", code[3:])
        if number in {1, 5} or number % 20 == 0 or number == len(codes):
            print(f"download codes={number}/{len(codes)} seconds={perf_counter() - tick:.2f}", flush=True)
    for kind, samples in cache.timings.items():
        print(f"endpoint kind={kind} requests={len(samples)} total={sum(samples):.2f} mean={sum(samples) / len(samples):.3f}", flush=True)
    cache.timings.clear()
    for source, samples in quotes.timings.items():
        print(f"quotes source={source} codes={len(samples)} total={sum(samples):.2f} mean={sum(samples) / len(samples):.3f}", flush=True)
    quotes.timings.clear()


def load_st_names():
    names = pd.read_parquet(RAW / "names" / "000503.parquet")
    history = pd.read_parquet(RAW / "sz_names" / "all.parquet")
    print(f"Sina name history cached columns={list(names)}", flush=True)
    print(f"SZSE name history columns={list(history)} rows={len(history)}", flush=True)
    dated_names = {}
    for symbol, changes in history.groupby("证券代码"):
        changes = changes.sort_values("变更日期", kind="stable")
        dates = pd.to_datetime(changes["变更日期"])
        after = changes["变更后简称"].astype("string").str.match(ST_PREFIX)
        states = pd.Series(after.array, index=dates).groupby(level=0).last()
        previous = changes["变更前简称"].astype("string").str.match(ST_PREFIX).iloc[0]
        if pd.notna(previous) and states.index[0] > pd.Timestamp(START):
            states.loc[pd.Timestamp(START)] = previous
        dated_names[symbol] = states.sort_index()
    return dated_names


def stock_frame(meta, dates, start, end, dated_names):
    code = meta.code
    symbol = code[3:]
    source = pd.read_parquet(QUOTES / "source" / f"{symbol}.parquet").source.iloc[0]
    raw, qfq = [pd.read_parquet(QUOTES / kind / f"{symbol}.parquet") for kind in ("raw", "qfq")]
    values = pd.read_parquet(RAW / "valuation" / f"{symbol}.parquet")
    legacy_raw = LEGACY / "adjust_3" / f"{code}.parquet"
    legacy_qfq = LEGACY / "adjust_2" / f"{code}.parquet"
    retired = pd.notna(meta.outDate) and meta.outDate <= pd.Timestamp(end)
    if source == "missing":
        if retired and legacy_raw.is_file() and legacy_qfq.is_file():
            frame = clean_stock(pd.read_parquet(legacy_raw), pd.read_parquet(legacy_qfq), meta)
            aligned = align_valuation(values, dates, pd.DatetimeIndex(frame.date))
            for column in ("peTTM", "pbMRQ", "psTTM"):
                frame[column] = aligned[column].to_numpy()
            frame["float_mcap_20d"] = aligned.float_mcap.rolling(20, min_periods=1).mean().to_numpy()
            return frame[frame.date.between(start, end)], "baostock", "baostock"
        return None, "missing", "missing"

    st_history = pd.Series(dtype="boolean")
    names = dated_names.get(code[3:]) if code.startswith("sz.") else None
    st_source = []
    if names is not None:
        st_history = names.reindex(dates, method="ffill")
        st_source.append("szse")
    if legacy_raw.is_file():
        old = pd.read_parquet(legacy_raw, columns=["date", "isST"])
        known = old[old.isST.isin(["0", "1"])]
        known = pd.Series(known.isST.eq("1").array, index=pd.to_datetime(known.date))
        st_history = known.combine_first(st_history)
        st_source.append("baostock")
    frame = clean_sina_stock(raw, qfq, values, meta, dates, st_history)
    if not frame.empty:
        frame = frame[frame.date.between(start, end)]
    return frame, source, "+".join(st_source) or "unknown"


def build(codes, start, end, suffix, dated_names, codes_path):
    tick = perf_counter()
    metadata, dates = load_inputs()
    selected = metadata.loc[sorted(codes)].reset_index(drop=True)
    reference = pq.read_schema(RAW / "panel_t1_reference.parquet")
    market = pd.read_parquet(RAW / "market_t1_reference.parquet").set_index("date").loc[start:end]
    totals = pd.Series(0., index=market.index)
    counts = pd.Series(0, index=market.index)
    target = CLEAN / f"panel_daily{suffix}.parquet"
    temporary = target.with_suffix(".partial")
    records = []
    with ExitStack() as stack:
        writer = None
        for meta in selected.itertuples(index=False):
            frame, source, st_source = stock_frame(meta, dates, start, end, dated_names)
            if frame is None or frame.empty:
                records.append((meta.code, meta.outDate, "missing", st_source, 0, None, None, 0, 0))
                continue
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if not table.schema.equals(reference):
                raise ValueError(f"{meta.code} 面板字段或类型与 T1 不一致: {table.schema}")
            if writer is None:
                writer = stack.enter_context(pq.ParquetWriter(temporary, table.schema))
            writer.write_table(table)
            rows = frame.set_index("date").ret.dropna()
            totals.loc[rows.index] += rows
            counts.loc[rows.index] += 1
            records.append((meta.code, meta.outDate, source, st_source, len(frame), frame.date.min(), frame.date.max(),
                            int(frame.suspended.sum()), int(frame.peTTM.notna().sum())))
        if writer is None:
            raise ValueError("所选证券均无日行情")

    audit = pd.DataFrame(records, columns=["code", "outDate", "source", "st_source", "rows", "first", "last", "suspended", "pe_rows"])
    report = check_panel(temporary, audit, codes_path)
    report["panel"]["path"] = str(target)
    report["request"] = phase_signature(codes, start, end)
    market["equal_weight_ret"] = totals.div(counts.where(counts.gt(0)))
    market["equal_weight_count"] = counts
    save_em(audit, RAW / f"coverage{suffix}.parquet")
    save_em(market.reset_index(), CLEAN / f"market_daily{suffix}.parquet")
    save_em(selected, CLEAN / f"selected_universe{suffix}.parquet")
    temporary.replace(target)
    output = RAW / f"validation{suffix}.json"
    temporary = output.with_suffix(".partial")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"validated panel={target.name} codes={(audit.rows > 0).sum()} rows={audit.rows.sum()} seconds={perf_counter() - tick:.2f}", flush=True)


def check_panel(path, audit, codes_path):
    panel = pd.read_parquet(path, columns=["date", "code", "tradestatus", "suspended", "isST", "is_st"])
    if (len(panel) != audit.rows.sum() or not panel.suspended.equals(panel.tradestatus.eq(0))
            or not panel.is_st.equals(panel.isST.eq(1))):
        raise ValueError(f"{path} 面板验证失败")
    return validate(path, codes_path, RAW / "panel_t1_reference.parquet")


def phase_signature(codes, start, end):
    return {"start": start, "end": end, "price_source": "sina_tencent", "codes_sha256": sha256("\n".join(sorted(codes)).encode()).hexdigest()}


def phase_ready(codes, start, end, suffix):
    report = RAW / f"validation{suffix}.json"
    if not report.is_file() or any(not (CLEAN / f"{name}{suffix}.parquet").is_file()
                                   for name in ("panel_daily", "market_daily", "selected_universe")):
        return False
    if json.loads(report.read_text(encoding="utf-8")).get("request") != phase_signature(codes, start, end):
        return False
    print(f"reuse validated panel_daily{suffix}.parquet", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--codes-file", type=Path, required=True)
    parser.add_argument("--next-codes-file", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    args = parser.parse_args()
    if not pd.Timestamp(START) <= pd.Timestamp(args.start) <= pd.Timestamp(args.end) <= pd.Timestamp(END):
        parser.error("日期必须位于现有交易日历范围内")
    codes = read_codes(args.codes_file)
    extra = read_codes(args.next_codes_file).difference(codes) if args.next_codes_file else None
    for name in ("panel", "market"):
        path = RAW / f"{name}_t1_reference.parquet"
        if not path.exists():
            save_em(pd.read_parquet(CLEAN / f"{name}_daily.parquet"), path)
    cache = EastmoneyCache(RAW, START, END)
    quotes = SinaCache(QUOTES, cache)
    dated_names = load_st_names()
    suffix = "_csi800" if extra is not None else ""
    if not phase_ready(codes, args.start, args.end, suffix):
        download(cache, quotes, codes)
        build(codes, args.start, args.end, suffix, dated_names, args.codes_file)

    if extra is not None and not phase_ready(codes | extra, args.start, args.end, ""):
        for name in ("panel_daily", "market_daily", "selected_universe"):
            canonical = CLEAN / f"{name}.parquet"
            temporary = canonical.with_suffix(".partial")
            copyfile(CLEAN / f"{name}{suffix}.parquet", temporary)
            temporary.replace(canonical)
        download(cache, quotes, extra)
        union = codes | extra
        union_codes = RAW / "union_codes.txt"
        union_codes.write_text("\n".join(sorted(union)) + "\n", encoding="utf-8")
        build(union, args.start, args.end, "", dated_names, union_codes)


if __name__ == "__main__":
    main()
