"""从 Plutus 正式数据集 finData/cn_ashare 构建 Themis 的日频面板与市场面板。

数据只从 Plutus 读取（规范见 D:/Github_Storage/Plutus/SPEC.md）；本项目不再保存行情缓存。
派生口径（与 legacy_make_panel_from_raw.py 相同）：停牌日价格沿用上一收盘价；前复权 = 价格 × adj_factor /
该股最后一个 adj_factor；PE、PB、流通市值最多前填 5 个交易日；float_mcap_20d 为 20 日均值。
输出 data/clean/panel_daily.parquet、data/clean/market_daily.parquet。
"""
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLUTUS = Path(os.environ.get("PLUTUS_ROOT", r"D:\Github_Storage\Plutus")) / "finData" / "cn_ashare"
OUT = ROOT / "data" / "clean"
INDEX_NAMES = {"000300.SH": "csi300", "000905.SH": "csi500", "000852.SH": "csi1000",
               "932000.CSI": "csi2000", "000001.SH": "sse"}


def main():
    manifest = json.loads((PLUTUS / "quality" / "manifest.json").read_text(encoding="utf-8"))
    p = pd.concat([pd.read_parquet(f) for f in sorted((PLUTUS / "daily").glob("*.parquet"))], ignore_index=True)
    sec = pd.read_parquet(PLUTUS / "reference" / "securities.parquet").set_index("ticker")
    p["date"] = pd.to_datetime(p.trade_date)
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    susp = p.is_suspended
    p["close"] = g.close.ffill()
    for c in ("open", "high", "low"):
        p[c] = p[c].fillna(p.close)
    p["pre_close"] = p.pre_close.fillna(g.close.shift(1)).fillna(p.close)
    ratio = p.adj_factor / p.groupby("ticker", sort=False).adj_factor.transform("last")
    for src, dst in (("open", "qfq_open"), ("high", "qfq_high"), ("low", "qfq_low"),
                     ("close", "qfq_close"), ("pre_close", "qfq_preclose")):
        p[dst] = p[src] * ratio
    p["ret"] = p.groupby("ticker", sort=False).qfq_close.pct_change(fill_method=None)
    p["turn"] = p.turnover_rate.where(~susp, 0)
    p["turn_f"] = p.turnover_rate_f.where(~susp, 0)
    p["pctChg"] = p["pct_change"].where(~susp, 0)
    g = p.groupby("ticker", sort=False)
    p["peTTM"] = g.pe_ttm.ffill(limit=5)
    p["pbMRQ"] = g.pb.ffill(limit=5)
    p["float_mcap"] = g.circ_mv.ffill(limit=5)
    p["float_mcap_20d"] = p.groupby("ticker", sort=False).float_mcap.transform(
        lambda s: s.rolling(20, min_periods=1).mean())
    active = ~susp
    p["limit_up"] = active & p.up_limit.notna() & (p.close.round(2) >= p.up_limit.round(2))
    p["limit_down"] = active & p.down_limit.notna() & (p.close.round(2) <= p.down_limit.round(2))
    p["code"] = p.ticker.str.slice(7).str.lower() + "." + p.ticker.str.slice(0, 6)
    p["preclose"] = p.pre_close
    p["suspended"] = susp
    p["ipoDate"] = p.ticker.map(sec.list_date)
    p["outDate"] = p.ticker.map(sec.delist_date)
    p["days_listed"] = (p.date - p.ipoDate).dt.days
    cols = ["date", "code", "open", "high", "low", "close", "preclose", "qfq_open", "qfq_high", "qfq_low",
            "qfq_close", "qfq_preclose", "volume", "amount", "turn", "turn_f", "pctChg", "peTTM", "pbMRQ",
            "float_mcap", "float_mcap_20d", "up_limit", "down_limit", "suspended", "is_st", "limit_up",
            "limit_down", "ret", "ipoDate", "outDate", "days_listed"]
    panel = p[cols].sort_values(["date", "code"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT / "panel_daily.parquet", index=False)

    idx = pd.read_parquet(PLUTUS / "index" / "index_daily.parquet")
    idx["date"] = pd.to_datetime(idx.trade_date)
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    market = pd.DataFrame(index=dates)
    for code, name in INDEX_NAMES.items():
        s = idx[idx.index_code == code].set_index("date").close.sort_index().reindex(dates)
        market[f"{name}_close"] = s
        market[f"{name}_ret"] = s.pct_change(fill_method=None)
    v = panel[~panel.suspended & panel.ret.notna()]
    ew = v.groupby("date").ret.agg(["mean", "size"])
    market["equal_weight_ret"] = ew["mean"]
    market["equal_weight_count"] = ew["size"]
    market.reset_index(names="date").to_parquet(OUT / "market_daily.parquet", index=False)
    info = {"source": str(PLUTUS), "plutus_manifest_built_at": manifest["built_at"],
            "plutus_schema_version": manifest["schema_version"], "rows": len(panel),
            "codes": int(panel.code.nunique())}
    (OUT / "panel_build.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
