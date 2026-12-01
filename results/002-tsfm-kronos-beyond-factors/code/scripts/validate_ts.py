import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from panel_validation import member_days, summarize_price_pairs, validate_schema


ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw" / "2021-01-01_2026-10-31"
RAW_TS = ROOT / "data" / "raw_ts"
RAW_EM = ROOT / "data" / "raw_em"
KEYS = ["date", "code"]
PRICE_FIELDS = ["ret", "close", "preclose", "turn", "peTTM", "volume", "amount"]
VALUATION = ["peTTM", "pbMRQ", "psTTM", "float_mcap_20d"]
PROVIDER_FIELDS = {
    "daily_basic": ["circ_mv"],
    "stk_limit": ["up_limit", "down_limit", "pre_close"],
    "suspend_d": ["suspend_type", "suspend_timing"],
}


def canonical_code(ts_code):
    parts = ts_code.str.fullmatch(r"[0-9]{6}\.(?:SH|SZ)")
    code = (ts_code.str[-2:].str.lower() + "." + ts_code.str[:6]).where(parts)
    return code.replace("sz.300114", "sz.302132")


def read_provider(raw_ts, endpoint, requested, start, end):
    fields = PROVIDER_FIELDS[endpoint]
    directory = raw_ts / endpoint
    parts = []
    for date in pd.date_range(start, end):
        path = directory / f"{date:%Y%m%d}.parquet"
        if not path.is_file():
            continue
        response = pd.read_parquet(path, columns=["ts_code", *fields])
        if endpoint != "suspend_d" and response.ts_code.eq("302132.SZ").any():
            response = response.loc[response.ts_code.ne("300114.SZ")]
        code = canonical_code(response.ts_code)
        part = response.loc[code.isin(requested), fields].assign(code=code, date=date)
        if not part.empty:
            parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*KEYS, *fields])


def compare_baostock(panel, raw):
    price_pairs = []
    st_pairs = []
    for code, observed in panel.groupby("code", sort=False):
        legacy_path = raw / "adjust_3" / f"{code}.parquet"
        if not legacy_path.is_file():
            continue
        fields = [*PRICE_FIELDS[1:], "isST"]
        old = pd.read_parquet(legacy_path, columns=["date", *fields])
        old.date = pd.to_datetime(old.date)
        old[fields] = old[fields].apply(pd.to_numeric).astype(float)
        old = old.set_index("date")
        observed = observed.set_index("date")
        st = observed[["is_st"]].join(old[["isST"]], how="inner", validate="one_to_one").dropna()
        if not st.empty:
            st_pairs.append(st)
        adjusted_path = raw / "adjust_2" / f"{code}.parquet"
        if adjusted_path.is_file():
            adjusted = pd.read_parquet(adjusted_path, columns=["date", "close"]).sort_values("date")
            adjusted.index = pd.to_datetime(adjusted.date)
            old["ret"] = pd.to_numeric(adjusted.close).pct_change(fill_method=None)
        else:
            old["ret"] = np.nan
        pairs = observed[PRICE_FIELDS].join(old[PRICE_FIELDS], how="inner", rsuffix="_t1", validate="one_to_one")
        if not pairs.empty:
            price_pairs.append(pairs.assign(code=code, source="tushare").reset_index())

    summary = {"codes": 0, "matched_days": 0}
    if price_pairs:
        pairs = pd.concat(price_pairs, ignore_index=True).replace([np.inf, -np.inf], np.nan)
        summary = summarize_price_pairs(pairs)
        for field in ("volume", "amount"):
            current, old = pairs[field], pairs[f"{field}_t1"]
            ratio = current.div(old).loc[current.gt(0) & old.gt(0)]
            summary[field] = {"positive_pairs": len(ratio)}
            if len(ratio):
                summary[field].update(median_ratio=float(ratio.median()),
                                      within_1pct_share=float(ratio.sub(1).abs().le(.01).mean()))
    if st_pairs:
        st = pd.concat(st_pairs, ignore_index=True)
        expected = st.isST.eq(1)
        summary["st"] = {"pairs": len(st), "baostock_st": int(expected.sum()),
                         "tushare_st": int(st.is_st.sum()),
                         "baostock_only": int((expected & ~st.is_st).sum()),
                         "tushare_only": int((st.is_st & ~expected).sum())}
    return summary


def compare_market_cap(basic, panel, raw_em):
    if basic.empty:
        return {"codes": 0, "pairs": 0}
    available = panel[KEYS].merge(basic[KEYS + ["circ_mv"]], on=KEYS, validate="one_to_one")
    pairs = []
    for code, group in available.groupby("code", sort=False):
        path = raw_em / "valuation" / f"{code[3:]}.parquet"
        if not path.is_file():
            continue
        em = pd.read_parquet(path, columns=["数据日期", "流通市值"])
        if em.empty:
            continue
        em = em.rename(columns={"流通市值": "eastmoney"}).assign(date=pd.to_datetime(em["数据日期"]))
        comparison = group.merge(em[["date", "eastmoney"]], on="date", validate="one_to_one")
        comparison["tushare"] = pd.to_numeric(comparison.circ_mv, errors="coerce") * 10000
        comparison["eastmoney"] = pd.to_numeric(comparison.eastmoney, errors="coerce")
        fields = ["tushare", "eastmoney"]
        comparison = comparison.loc[np.isfinite(comparison[fields]).all(axis=1) & comparison[fields].gt(0).all(axis=1)]
        if not comparison.empty:
            pairs.append(comparison)
    if not pairs:
        return {"codes": 0, "pairs": 0}
    combined = pd.concat(pairs, ignore_index=True)
    relative = combined.tushare.sub(combined.eastmoney).abs().div(combined.eastmoney)
    correlation = None
    if combined.tushare.nunique() > 1 and combined.eastmoney.nunique() > 1:
        correlation = float(combined.tushare.corr(combined.eastmoney))
    return {"codes": len(pairs), "pairs": len(combined),
            "pearson": correlation,
            "relative_diff_median": float(relative.median()), "relative_diff_p95": float(relative.quantile(.95))}


def compare_szse_st(panel, raw_em):
    path = raw_em / "sz_names" / "all.parquet"
    if not path.is_file():
        return {"pairs": 0}
    history = pd.read_parquet(path).rename(columns={"证券代码": "symbol", "变更日期": "date",
                                                  "变更前简称": "before", "变更后简称": "after"})
    history.date = pd.to_datetime(history.date)
    history["code"] = ("sz." + history.symbol.astype("string")).replace("sz.300114", "sz.302132")
    history = history.sort_values("date", kind="stable").drop_duplicates(KEYS, keep="last")
    labels = {}
    for code, group in history.groupby("code", sort=False):
        dates = group.set_index("date")
        labels[code] = (dates.after.astype("string").str.match(r"^S?\*?ST", case=False), dates.before.iloc[0])
    pairs = []
    for code, group in panel.loc[panel.code.isin(labels), [*KEYS, "is_st"]].groupby("code", sort=False):
        label, before = labels[code]
        expected = label.reindex(pd.DatetimeIndex(group.date), method="ffill")
        if pd.notna(before):
            first_state = bool(pd.Series([before]).str.match(r"^S?\*?ST", case=False).iloc[0])
            expected.loc[expected.index < label.index[0]] = first_state
        paired = group.assign(szse=expected.array).dropna(subset=["szse"])
        if not paired.empty:
            pairs.append(paired)
    if not pairs:
        return {"pairs": 0}
    combined = pd.concat(pairs, ignore_index=True)
    mismatch = combined.loc[combined.is_st.ne(combined.szse)]
    examples = mismatch.head(15).assign(date=lambda frame: frame.date.dt.strftime("%Y-%m-%d"))
    return {"codes": len(pairs), "pairs": len(combined), "szse_st": int(combined.szse.sum()),
            "tushare_st": int(combined.is_st.sum()), "szse_only": int((mismatch.szse & ~mismatch.is_st).sum()),
            "tushare_only": int((mismatch.is_st & ~mismatch.szse).sum()),
            "disagreement_codes": {str(code): int(count) for code, count in mismatch.code.value_counts().head(20).items()},
            "examples": examples.to_dict("records")}


def examples(frame, columns, count=15):
    sample = frame[columns].head(count).copy()
    sample["date"] = sample.date.dt.strftime("%Y-%m-%d")
    return json.loads(sample.to_json(orient="records", force_ascii=False))


def compare_suspensions(panel, suspend):
    official = suspend.loc[suspend.suspend_type.eq("S")].copy()
    if "suspend_timing" not in official:
        official["suspend_timing"] = pd.NA
    official["full_day"] = official.suspend_timing.astype("string").fillna("").str.strip().isin(["", "全天", "09:30-15:00"])
    official = official.sort_values("full_day", ascending=False).drop_duplicates(KEYS)
    joint = panel[KEYS + ["suspended"]].merge(official[KEYS + ["full_day", "suspend_timing"]], on=KEYS,
                                             how="left", indicator=True, validate="one_to_one")
    any_event = joint._merge.eq("both")
    full_day = joint.full_day.eq(True)
    panel_only = joint.suspended & ~any_event
    official_only = ~joint.suspended & full_day
    return {"rows": len(joint), "panel_suspensions": int(joint.suspended.sum()),
            "official_s_events": int(any_event.sum()), "official_full_day": int(full_day.sum()),
            "panel_and_any_event": int((joint.suspended & any_event).sum()),
            "panel_and_full_day": int((joint.suspended & full_day).sum()),
            "panel_only": int(panel_only.sum()), "official_full_day_but_panel_trading": int(official_only.sum()),
            "official_timed_events": int((any_event & ~full_day).sum()),
            "full_day_agreement": float(joint.suspended.eq(full_day).mean()),
            "panel_only_examples": examples(joint.loc[panel_only], KEYS),
            "official_only_examples": examples(joint.loc[official_only], KEYS + ["suspend_timing"])}


def compare_limits(panel, limits):
    columns = KEYS + ["close", "preclose", "is_st", "days_listed", "limit_up", "limit_down"]
    n_trading = int((~panel.suspended).sum())
    matched = panel.loc[~panel.suspended, columns].merge(limits, on=KEYS, validate="one_to_one")
    matched = matched.loc[matched["up_limit"].gt(0) & matched["down_limit"].gt(0)].copy()
    if matched.empty:
        return {"rows": 0, "panel_trading_rows": n_trading}
    growth = matched.code.str.startswith("sz.30")
    star = matched.code.str.startswith(("sh.688", "sh.689"))
    matched["board"] = np.select([star, growth], ["star", "chinext"], default="main")
    rate = np.select([matched.is_st, growth | star], [5, 20], default=10)
    reference = (matched.preclose * 100).round()
    official_up = (matched.up_limit * 100).round()
    official_down = (matched.down_limit * 100).round()
    close = (matched.close * 100).round()
    matched["expected_up"] = ((reference * (100 + rate) + 50) // 100).clip(lower=reference + 1) / 100
    matched["expected_down"] = ((reference * (100 - rate) + 50) // 100).clip(upper=reference - 1) / 100
    matched["official_hit_up"] = close.eq(official_up)
    matched["official_hit_down"] = close.eq(official_down)
    matched["flags_match"] = matched.limit_up.eq(matched.official_hit_up) & matched.limit_down.eq(matched.official_hit_down)
    matched["bounds_match"] = (matched.expected_up * 100).round().eq(official_up) & (matched.expected_down * 100).round().eq(official_down)
    posted_reference = (matched.pre_close * 100).round() if "pre_close" in matched else reference
    matched["reference_match"] = reference.eq(posted_reference)
    matched["official_rate"] = "other"
    for candidate in (5, 10, 20, 30):
        up = ((posted_reference * (100 + candidate) + 50) // 100).clip(lower=posted_reference + 1)
        down = ((posted_reference * (100 - candidate) + 50) // 100).clip(upper=posted_reference - 1)
        matched.loc[official_up.eq(up) & official_down.eq(down), "official_rate"] = str(candidate)
    bounds = matched.loc[~matched.bounds_match]
    mismatches = matched.loc[~matched.flags_match]
    result = {"rows": len(matched), "panel_trading_rows": n_trading,
              "flag_agreement": float(matched.flags_match.mean()),
              "both_bounds_agreement": float(matched.bounds_match.mean()),
              "official_limit_up_days": int(matched.official_hit_up.sum()), "official_limit_down_days": int(matched.official_hit_down.sum()),
              "flag_mismatches": len(mismatches), "bound_mismatches": len(bounds),
              "bound_mismatches_refprice_mismatch": int((~bounds.reference_match).sum()),
              "bound_mismatches_listed_lt_10_days": int(bounds.days_listed.lt(10).sum()),
              "bound_mismatches_st": int(bounds.is_st.sum()),
              "flag_mismatches_listed_lt_10_days": int(mismatches.days_listed.lt(10).sum()),
              "flag_mismatches_st": int(mismatches.is_st.sum()),
              "bound_mismatches_official_rate": {rate: int(n) for rate, n in bounds.official_rate.value_counts().items()},
              "flag_mismatches_official_rate": {rate: int(n) for rate, n in mismatches.official_rate.value_counts().items()},
              "flag_mismatches_by_year": {str(year): int(n) for year, n in mismatches.date.dt.year.value_counts().items()},
              "by_board": {name: {"rows": len(group), "flag_agreement": float(group.flags_match.mean()),
                                  "both_bounds_agreement": float(group.bounds_match.mean())}
                           for name, group in matched.groupby("board")}}
    diagnostics = [*KEYS, "board", "days_listed", "is_st", "preclose", "close", "expected_up", "expected_down",
                   "up_limit", "down_limit", "official_rate", "limit_up", "limit_down", "official_hit_up", "official_hit_down"]
    if "pre_close" in matched:
        diagnostics.append("pre_close")
    result["flag_mismatch_examples"] = examples(mismatches, diagnostics)
    result["bound_mismatch_examples"] = examples(bounds, diagnostics)
    return result


def validate(panel_path, codes_path, legacy_path, *, raw_ts=RAW_TS, provider=None, raw=RAW, raw_em=RAW_EM,
             pit_path=CLEAN / "universe_pit.parquet"):
    count = validate_schema(panel_path, legacy_path)
    columns = KEYS + sorted(set(PRICE_FIELDS + VALUATION + ["outDate", "is_st", "suspended", "days_listed", "limit_up", "limit_down"]))
    panel = pd.read_parquet(panel_path, columns=columns)
    requested = set(codes_path.read_text(encoding="utf-8-sig").split())
    actual = set(panel.code)
    if panel.empty or panel.duplicated(KEYS).any() or actual - requested:
        raise ValueError("面板为空、主键重复或包含未请求的股票代码")
    start, end = panel.date.min(), panel.date.max()
    calendar = pd.read_parquet(raw / "calendar.parquet")
    dates = pd.to_datetime(calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"])
    if not panel.date.isin(dates).all():
        raise ValueError("面板存在非交易日")

    legacy_basic = pd.read_parquet(raw / "stock_basic.parquet")
    known_delisted = set(legacy_basic.loc[legacy_basic.outDate.ne("") & legacy_basic.outDate.le(calendar.calendar_date.max()), "code"])
    known_delisted.update(panel.loc[panel.outDate.notna() & panel.outDate.le(pd.Timestamp(calendar.calendar_date.max())), "code"])
    delisted_path = raw_ts / "stock_basic" / "D.parquet"
    if delisted_path.is_file():
        delisted = pd.read_parquet(delisted_path, columns=["ts_code", "delist_date"])
        retired = pd.to_datetime(delisted.delist_date, format="%Y%m%d", errors="coerce").le(pd.Timestamp(calendar.calendar_date.max()))
        known_delisted.update(canonical_code(delisted.loc[retired & delisted.ts_code.ne("300114.SZ"), "ts_code"]).dropna())
    delisted = requested & known_delisted

    if provider is None:
        provider = {endpoint: read_provider(raw_ts, endpoint, requested, start, end) for endpoint in PROVIDER_FIELDS}
    normalized = {}
    for endpoint in PROVIDER_FIELDS:
        table = provider[endpoint]
        if isinstance(table, Path):
            table = pd.read_parquet(table)
        if not pd.api.types.is_datetime64_any_dtype(table.date):
            table = table.assign(date=pd.to_datetime(table.date))
        normalized[endpoint] = table
    return {
        "panel": {"path": str(panel_path), "columns": count, "rows": len(panel), "codes": len(actual),
                  "requested": len(requested), "start": str(start.date()), "end": str(end.date()),
                  "suspension_rows": int(panel.suspended.sum()),
                  "valuation_nonnull": {col: int(panel[col].count()) for col in VALUATION}},
        "coverage": {"missing_codes": sorted(requested - actual), "delisted_requested": len(delisted),
                     "delisted_present": len(delisted & actual), "delisted_missing": sorted(delisted - actual)},
        "membership": member_days(panel, requested, pit_path),
        "baostock": compare_baostock(panel, raw),
        "eastmoney_float_cap": compare_market_cap(normalized["daily_basic"], panel, raw_em),
        "cached_szse_name_history": compare_szse_st(panel, raw_em),
        "suspensions": compare_suspensions(panel, normalized["suspend_d"]),
        "limits": compare_limits(panel, normalized["stk_limit"]),
    }


def main():
    parser = argparse.ArgumentParser(description="离线核对 Tushare 面板与历史缓存")
    parser.add_argument("--panel", type=Path, default=CLEAN / "panel_daily.parquet")
    parser.add_argument("--codes-file", type=Path, required=True)
    parser.add_argument("--legacy-panel", type=Path, default=RAW_EM / "panel_t1_reference.parquet")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(args.panel, args.codes_file, args.legacy_panel)
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
