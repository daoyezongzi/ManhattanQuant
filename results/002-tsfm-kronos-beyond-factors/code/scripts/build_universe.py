from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kdata.universe import INDEXES, PLUTUS_DATA, load_membership, membership_dates, universe


def main():
    start = pd.Timestamp("2021-01-01")
    clean = ROOT / "data" / "clean"
    raw = ROOT / "data" / "raw" / "2021-01-01_2026-10-31"
    basic = pd.read_parquet(raw / "stock_basic.parquet").set_index("code", verify_integrity=True)
    dates = membership_dates(INDEXES[0])
    flags = [f"in_{index}" for index in INDEXES]
    parts = []
    for index, flag in zip(INDEXES, flags):
        if not membership_dates(index).equals(dates):
            raise ValueError(f"{index} 的成分日历和 {INDEXES[0]} 不一致")
        members = load_membership(index)
        parts.append(members.assign(**{flag: True}).set_index(["date", "code"])[flag])
        counts = members.groupby("date").size().reindex(dates, fill_value=0)
        path = PLUTUS_DATA / index
        quality = pd.read_csv(path / "membership_quality.csv")
        versions = pd.read_csv(path / "membership_versions.csv")
        check_columns = ["count_in_range", "count_matches_metadata", "hash_matches_metadata",
                         "unique_members", "changed_from_previous"]
        boolean_columns = quality.select_dtypes(include="bool").columns.union(check_columns)
        failed = quality[boolean_columns].ne(True).sum().to_dict()
        print(f"{index}: quality_rows={len(quality)} version_rows={len(versions)} "
              f"failed_by_column={failed} sources={versions['source_type'].value_counts().to_dict()} "
              f"daily_counts={counts.value_counts().sort_index().to_dict()} "
              f"daily_counts_since_2021={counts.loc[start:].value_counts().sort_index().to_dict()} "
              f"first_nonzero={counts[counts.gt(0)].index.min().date()}", flush=True)
        if any(failed.values()):
            raise ValueError(f"{index} 的成分版本未通过质量检查")
    panel = pd.concat(parts, axis=1).notna().sort_index().reset_index()
    clean.mkdir(parents=True, exist_ok=True)
    temporary = clean / "universe_pit.partial"
    panel.to_parquet(temporary, index=False)
    temporary.replace(clean / "universe_pit.parquet")

    recent = panel.loc[panel.date.ge(start)]
    phase1 = set(recent.loc[recent.in_csi300 | recent.in_csi500, "code"]) | universe(start, "csi800")
    all_codes = set(recent.code) | universe(start, "csi1800")
    print(f"pit_rows={len(panel)} calendar_rows={len(dates)} first={dates[0].date()} last={dates[-1].date()}",
          flush=True)
    for name, codes in (("csi800", phase1), ("csi1000_extra", all_codes - phase1), ("csi1800", all_codes)):
        (clean / f"{name}_codes.txt").write_text("".join(f"{code}\n" for code in sorted(codes)), encoding="ascii")
        known = basic.reindex(sorted(codes))
        delisted = pd.to_datetime(known.outDate.replace("", pd.NA))
        missing = sorted(codes - set(basic.index))
        cached = sum(all((raw / f"adjust_{flag}" / f"{code}.parquet").is_file() for flag in ("2", "3"))
                     for code in codes)
        print(f"{name}: codes={len(codes)} delisted={delisted.notna().sum()} "
              f"delisted_through_2026_08_12={delisted.le(dates[-1]).sum()} "
              f"delisted_through_2026_10_31={delisted.le('2026-10-31').sum()} "
              f"complete_cache={cached} missing_stock_basic={missing}", flush=True)


if __name__ == "__main__":
    main()
