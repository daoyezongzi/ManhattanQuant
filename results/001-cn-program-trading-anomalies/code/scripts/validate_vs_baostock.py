"""与 BaoStock 独立缓存（只读，环境变量 BAOSTOCK_DIR 指向其 adjust_2/adjust_3 所在目录）逐日对照面板。

BaoStock adjust_3 为不复权、adjust_2 为前复权。比较：不复权收盘价、日收益（前复权）、换手、PE、PB、ST、停牌。
输出 outputs/validation_baostock.csv 与 outputs/validation_baostock.json。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import os  # noqa: E402

BS = Path(os.environ["BAOSTOCK_DIR"])
OUT = ROOT / "outputs"


def main():
    panel = pd.read_parquet(ROOT / "data" / "clean" / "panel_daily.parquet",
                            columns=["date", "code", "close", "ret", "turn", "peTTM", "pbMRQ", "is_st", "suspended"])
    raw_files = {p.stem: p for p in (BS / "adjust_3").glob("s[hz].*.parquet")}
    qfq_files = {p.stem: p for p in (BS / "adjust_2").glob("s[hz].*.parquet")}
    codes = sorted(set(raw_files) & set(qfq_files) & set(panel.code.unique()))
    rows = []
    pk = panel.set_index(["code", "date"]).sort_index()
    for c in codes:
        r = pd.read_parquet(raw_files[c])
        q = pd.read_parquet(qfq_files[c])
        if "turn" not in r.columns or "close" not in q.columns:
            continue
        b = r[["date", "close", "turn", "peTTM", "pbMRQ", "isST", "tradestatus"]].copy()
        b["date"] = pd.to_datetime(b.date)
        qq = q[["date", "close"]].rename(columns={"close": "qfq"})
        qq["date"] = pd.to_datetime(qq.date)
        b = b.merge(qq, on="date")
        for col in ["close", "turn", "peTTM", "pbMRQ", "isST", "tradestatus", "qfq"]:
            b[col] = pd.to_numeric(b[col].replace("", np.nan), errors="coerce")
        b["bs_ret"] = b.qfq.pct_change()
        try:
            t = pk.loc[c].reset_index()
        except KeyError:
            continue
        m = b.merge(t, on="date", how="inner", suffixes=("_bs", ""))
        m["code"] = c
        rows.append(m)
    m = pd.concat(rows, ignore_index=True)
    tr = m[(m.tradestatus == 1) & ~m.suspended]

    def share(x):
        return float(np.mean(x)) if len(x) else np.nan

    res = {
        "codes_compared": int(m.code.nunique()), "rows_compared": int(len(m)),
        "close_equal_share": share(np.isclose(tr.close_bs, tr.close, atol=0.005)),
        "ret_abs_diff_p99": float(np.nanpercentile((tr.bs_ret - tr.ret).abs(), 99)),
        "ret_abs_diff_max": float((tr.bs_ret - tr.ret).abs().max()),
        "ret_corr": float(tr[["bs_ret", "ret"]].corr().iloc[0, 1]),
        "turn_rel_diff_median": float(((tr.turn_bs - tr.turn).abs() / tr.turn_bs.abs().clip(lower=1e-9)).median()),
        "turn_within_1pct_share": share(((tr.turn_bs - tr.turn).abs() <= 0.01 * tr.turn_bs.abs() + 1e-4)),
        "pe_within_1pct_share": share(((tr.peTTM_bs - tr.peTTM).abs() <= 0.01 * tr.peTTM_bs.abs() + 1e-3)
                                      [tr.peTTM_bs.notna() & tr.peTTM.notna()]),
        "pb_within_1pct_share": share(((tr.pbMRQ_bs - tr.pbMRQ).abs() <= 0.01 * tr.pbMRQ_bs.abs() + 1e-3)
                                      [tr.pbMRQ_bs.notna() & tr.pbMRQ.notna()]),
        "st_agree_share": share((m.isST == 1) == m.is_st),
        "st_bs_rows": int((m.isST == 1).sum()), "st_ts_rows": int(m.is_st.sum()),
        "st_bs_only": int(((m.isST == 1) & ~m.is_st).sum()), "st_ts_only": int(((m.isST != 1) & m.is_st).sum()),
        "susp_agree_share": share((m.tradestatus == 0) == m.suspended),
        "susp_bs_only": int(((m.tradestatus == 0) & ~m.suspended).sum()),
        "susp_ts_only": int(((m.tradestatus != 0) & m.suspended).sum()),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "validation_baostock.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    worst = (tr.assign(d=(tr.bs_ret - tr.ret).abs()).sort_values("d", ascending=False)
             [["code", "date", "bs_ret", "ret", "close_bs", "close"]].head(30))
    worst.to_csv(OUT / "validation_baostock_worst_ret.csv", index=False)
    st_diff = m[(m.isST == 1) != m.is_st].groupby("code").size().sort_values(ascending=False).head(30)
    st_diff.to_csv(OUT / "validation_baostock_st_diff.csv")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
