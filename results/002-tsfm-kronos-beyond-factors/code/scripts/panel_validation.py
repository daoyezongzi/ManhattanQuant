import json

import pandas as pd
import pyarrow.parquet as pq


KEYS = ["date", "code"]
PRICE_FIELDS = ["ret", "close", "preclose", "turn", "peTTM"]


def validate_schema(panel_path, legacy_path):
    panel = pq.read_schema(panel_path)
    legacy = pq.read_schema(legacy_path)
    if not panel.equals(legacy):
        raise ValueError(f"面板列名、顺序或数据类型与 T1 不一致\nT1:\n{legacy}\nT1c:\n{panel}")
    panel_metadata = json.loads(panel.metadata[b"pandas"])
    legacy_metadata = json.loads(legacy.metadata[b"pandas"])
    if panel_metadata["columns"] != legacy_metadata["columns"]:
        raise ValueError("面板保存的 pandas 列数据类型与 T1 不一致")
    return len(panel)


def member_days(panel, requested, pit_path):
    pit = pd.read_parquet(pit_path)
    pit = pit.loc[pit.date.between(panel.date.min(), panel.date.max()) & pit.code.isin(requested)]
    joined = pit.merge(panel[KEYS + ["is_st", "suspended", "days_listed"]], on=KEYS,
                       how="left", indicator=True, validate="one_to_one")
    csi800 = joined.in_csi300 | joined.in_csi500
    result = {}
    for name, members in [("csi800", joined.loc[csi800]), ("csi1800", joined)]:
        present = members.loc[members._merge.eq("both")]
        flagged = present.is_st.eq(True)
        otherwise_eligible = present.suspended.eq(False) & present.days_listed.ge(250)
        result[name] = {
            "member_days_in_requested_codes": len(members),
            "present": len(present),
            "missing": len(members) - len(present),
            "st": int(flagged.sum()),
            "st_otherwise_eligible": int((flagged & otherwise_eligible).sum()),
        }
    return result


def summarize_price_pairs(pairs):
    summary = {"codes": int(pairs.code.nunique()), "matched_days": len(pairs)}
    for field in PRICE_FIELDS:
        valid = pairs[[field, f"{field}_t1"]].dropna()
        current, old = valid.iloc[:, 0], valid.iloc[:, 1]
        stats = {"pairs": len(valid)}
        if len(valid):
            absolute = (current - old).abs()
            if field == "ret":
                correlation = current.corr(old) if current.nunique() > 1 and old.nunique() > 1 else None
                largest = absolute.idxmax()
                stats.update(pearson=correlation, max_abs_diff=float(absolute.loc[largest]),
                             max_abs_diff_at={"date": str(pairs.at[largest, "date"].date()),
                                              "code": pairs.at[largest, "code"],
                                              "source": pairs.at[largest, "source"],
                                              "panel": float(current.loc[largest]),
                                              "baostock": float(old.loc[largest])})
            if field in {"close", "preclose", "turn"}:
                stats["equality_share"] = float(absolute.le(1e-8).mean())
                stats["equality_at_2dp_share"] = float(current.round(2).eq(old.round(2)).mean())
            if field == "turn":
                stats["equality_at_4dp_share"] = float(current.round(4).eq(old.round(4)).mean())
                ratio = current.loc[current.gt(0) & old.gt(0)].div(old).dropna()
                stats["positive_pairs"] = len(ratio)
                stats["positive_median_ratio"] = float(ratio.median()) if len(ratio) else None
            if field == "peTTM":
                relative = absolute.div(old.abs().where(old.ne(0))).dropna()
                stats["relative_diff_pairs"] = len(relative)
                if len(relative):
                    stats.update(relative_diff_median=float(relative.median()),
                                 relative_diff_p95=float(relative.quantile(.95)),
                                 relative_diff_p99=float(relative.quantile(.99)),
                                 relative_diff_max=float(relative.max()))
        summary[field] = stats
    return summary
