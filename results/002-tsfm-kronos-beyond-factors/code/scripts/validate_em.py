import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from panel_validation import KEYS, PRICE_FIELDS, member_days, summarize_price_pairs, validate_schema

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw" / "2021-01-01_2026-10-31"
RAW_EM = ROOT / "data" / "raw_em"
RAW_SINA = ROOT / "data" / "raw_sina"
VALUATION = ["peTTM", "pbMRQ", "psTTM", "float_mcap_20d"]


def cache_rows(path):
    return pq.read_metadata(path).num_rows if path.exists() else 0


def quote_sources(requested, raw_sina):
    sources = {}
    for code in sorted(requested):
        path = raw_sina / "source" / f"{code[3:]}.parquet"
        if not path.is_file():
            continue
        labels = pd.read_parquet(path, columns=["source"]).source
        if len(labels) != 1 or not labels.isin(["sina", "tencent", "missing"]).all():
            raise ValueError(f"{code} 行情来源记录无效")
        sources[code] = labels.iloc[0]
    return sources


def compare_prices(panel, providers, raw):
    price_matches = []
    st_matches = []
    for code, group in panel.groupby("code", sort=False):
        raw_path = raw / "adjust_3" / f"{code}.parquet"
        if not raw_path.exists():
            continue
        numeric = ["close", "preclose", "turn", "peTTM", "isST"]
        legacy = pd.read_parquet(raw_path, columns=["date", *numeric])
        legacy.date = pd.to_datetime(legacy.date)
        legacy[numeric] = legacy[numeric].apply(pd.to_numeric)
        legacy = legacy.set_index("date")
        observed = group.set_index("date")
        st_pair = observed[["is_st"]].join(legacy[["isST"]], how="inner", validate="one_to_one")
        st_matches.append(st_pair.loc[st_pair.isST.notna()])

        qfq_path = raw / "adjust_2" / f"{code}.parquet"
        if code not in providers or not qfq_path.exists():
            continue
        qfq = pd.read_parquet(qfq_path, columns=["date", "close"]).sort_values("date")
        qfq.date = pd.to_datetime(qfq.date)
        old_returns = pd.to_numeric(qfq.set_index("date").close).pct_change(fill_method=None)
        legacy["ret"] = old_returns
        paired = observed[PRICE_FIELDS].join(
            legacy[PRICE_FIELDS], how="inner", rsuffix="_t1", validate="one_to_one"
        )
        if len(paired):
            price_matches.append(paired.assign(code=code, source=providers[code]).reset_index())

    summary = {"codes": 0, "matched_days": 0}
    if st_matches:
        st = pd.concat(st_matches, ignore_index=True)
        summary["st_comparison"] = {
            "matched_days": len(st),
            "t1_st_days": int(st.isST.eq(1).sum()),
            "t1_st_but_panel_not_st": int((st.isST.eq(1) & ~st.is_st).sum()),
            "panel_st_but_t1_not_st": int((st.isST.ne(1) & st.is_st).sum()),
        }
    if not price_matches:
        return summary
    pairs = pd.concat(price_matches, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    summary.update(summarize_price_pairs(pairs))
    summary["by_quote_source"] = {label: summarize_price_pairs(group) for label, group in pairs.groupby("source")}
    return summary


def compare_sina_inputs(panel, sina, valuation, raw_sina, raw_em):
    cap_pairs = []
    turn_ratios = []
    cap_codes = 0
    turn_codes = 0
    for code, group in panel.groupby("code", sort=False):
        if code not in sina:
            continue
        symbol = code[3:]
        daily = pd.read_parquet(raw_sina / "raw" / f"{symbol}.parquet", columns=["date", "close", "outstanding_share", "turnover"])
        daily.date = pd.to_datetime(daily.date)
        daily = daily.set_index("date").reindex(group.date)
        turnover = pd.to_numeric(daily.turnover)
        panel_turn = group.set_index("date").turn
        positive = turnover.gt(0) & panel_turn.gt(0) & np.isfinite(turnover) & np.isfinite(panel_turn)
        if positive.any():
            turn_codes += 1
            turn_ratios.append(panel_turn[positive].div(turnover[positive]))
        if code not in valuation:
            continue
        values = pd.read_parquet(raw_em / "valuation" / f"{symbol}.parquet", columns=["数据日期", "流通市值"])
        east = values.set_index(pd.to_datetime(values["数据日期"]))["流通市值"].rename("eastmoney")
        observed = pd.to_numeric(daily.outstanding_share).mul(pd.to_numeric(daily.close)).rename("sina")
        joint = observed.to_frame().join(east, how="inner", validate="one_to_one").dropna()
        joint = joint.loc[np.isfinite(joint).all(axis=1) & joint.gt(0).all(axis=1)]
        if len(joint):
            cap_codes += 1
            cap_pairs.append(joint)
    cap_summary = {"codes": cap_codes, "pairs": 0}
    if cap_pairs:
        pairs = pd.concat(cap_pairs, ignore_index=True)
        absolute = (pairs.sina - pairs.eastmoney).abs().div(pairs.eastmoney)
        correlation = pairs.sina.corr(pairs.eastmoney) if pairs.sina.nunique() > 1 and pairs.eastmoney.nunique() > 1 else None
        cap_summary.update(pairs=len(pairs), pearson=correlation, relative_diff_median=float(absolute.median()),
                           relative_diff_p95=float(absolute.quantile(.95)))
    turn_summary = {"codes": turn_codes, "positive_pairs": 0}
    if turn_ratios:
        ratios = pd.concat(turn_ratios, ignore_index=True)
        turn_summary.update(positive_pairs=len(ratios), median_panel_to_raw_ratio=float(ratios.median()),
                            share_scaled_by_100=float(np.isclose(ratios, 100, rtol=0, atol=1e-8).mean()))
    return {"float_market_cap": cap_summary, "turnover_units": turn_summary}


def validate(panel_path, codes_path, legacy_path, *, raw=RAW, raw_em=RAW_EM,
             raw_sina=RAW_SINA, pit_path=CLEAN / "universe_pit.parquet"):
    column_count = validate_schema(panel_path, legacy_path)
    panel = pd.read_parquet(panel_path, columns=KEYS + ["close", "preclose", "turn", "ret", "is_st",
                                                       "suspended", "days_listed", *VALUATION])
    requested = set(codes_path.read_text(encoding="utf-8-sig").split())
    present = set(panel.code)
    if present - requested:
        raise ValueError(f"面板包含未请求的代码: {', '.join(sorted(present - requested))}")
    if panel.duplicated(KEYS).any():
        raise ValueError("面板包含重复的 date, code 主键")
    calendar = pd.read_parquet(raw / "calendar.parquet")
    dates = pd.DatetimeIndex(calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"])
    if not panel.date.isin(dates).all():
        raise ValueError("面板包含非交易日记录")

    basic = pd.read_parquet(raw / "stock_basic.parquet")
    delisted = set(basic.loc[basic.outDate.ne("") & basic.outDate.le(calendar.calendar_date.max()), "code"])
    delisted &= requested
    cache = {kind: {code for code in requested if cache_rows(directory / kind / f"{code[3:]}.parquet")}
             for kind, directory in [("raw", raw_sina), ("qfq", raw_sina), ("valuation", raw_em)]}
    recorded = quote_sources(requested, raw_sina)
    downloaded = cache["raw"] & cache["qfq"]
    labelled = {code for code, label in recorded.items() if label in {"sina", "tencent"}}
    if downloaded != labelled:
        raise ValueError(f"行情缓存与来源记录不一致: {', '.join(sorted(downloaded ^ labelled))}")
    providers = {code: recorded[code] for code in present & downloaded}
    sina = {code for code, label in providers.items() if label == "sina"}
    tencent = set(providers) - sina
    fallback = present - set(providers)
    missing = requested - present
    no_quotes = {code for code, label in recorded.items() if label == "missing"}
    return {
        "panel": {"path": str(panel_path), "columns": column_count, "rows": len(panel),
                  "codes": len(present), "requested": len(requested),
                  "start": str(panel.date.min().date()), "end": str(panel.date.max().date()),
                  "suspension_rows": int(panel.suspended.sum()),
                  "valuation_nonnull": {col: int(panel[col].count()) for col in VALUATION}},
        "coverage": {"cache_with_data": {kind: len(codes) for kind, codes in cache.items()},
                     "sina_codes": len(sina), "tencent_codes": sorted(tencent),
                     "fallback_codes": sorted(fallback), "no_quotes_codes": sorted(no_quotes),
                     "missing_codes": sorted(missing), "delisted_requested": len(delisted),
                     "delisted_sina": len(delisted & sina), "delisted_tencent": sorted(delisted & tencent),
                     "delisted_without_sina_tencent": sorted(delisted & no_quotes),
                     "delisted_fallback": sorted(delisted & fallback),
                     "delisted_missing": sorted(delisted & missing),
                     "valuation_unavailable_codes": sorted(set(providers) - cache["valuation"])},
        "membership": member_days(panel, requested, pit_path),
        "comparison": compare_prices(panel, providers, raw),
        "sina_inputs": compare_sina_inputs(panel, sina, cache["valuation"], raw_sina, raw_em),
    }


def main():
    parser = argparse.ArgumentParser(description="离线核对新浪、腾讯行情、东方财富估值、T1 缓存及历史指数成员日")
    parser.add_argument("--panel", type=Path, default=CLEAN / "panel_daily.parquet")
    parser.add_argument("--codes-file", type=Path, required=True)
    parser.add_argument("--legacy-panel", type=Path, default=RAW_EM / "panel_t1_reference.parquet")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(args.panel, args.codes_file, args.legacy_panel)
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
        print(f"{args.output}: {result['panel']['rows']:,} 行，{result['comparison']['codes']} 只交叉验证股票")
    else:
        print(report)


if __name__ == "__main__":
    main()
