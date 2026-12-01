import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kmain.data import OOS_START, coverage, merge_signals, missing_oos, read_signals, study_dates


def run(root: Path, allow_partial: bool = False, output_dir: Path | None = None) -> int:
    clean = root / "data" / "clean"
    calendar = pd.DatetimeIndex(pd.read_parquet(clean / "market_daily_csi800_plutus.parquet", columns=["date"]).date)
    dates = study_dates(calendar)
    weekly = pd.read_parquet(clean / "factors_weekly_plutus.parquet")
    weekly = weekly.loc[weekly.index.get_level_values("date").isin(dates)]
    signals, files = read_signals(root / "outputs/kronos/small", dates)
    panel = merge_signals(weekly, signals)
    daily, monthly = coverage(panel, dates, files)
    missing = missing_oos(daily)
    tag = "SMOKE" if allow_partial else "T5"
    print(f"{tag} | {len(files)}/{len(dates)} dates present; "
          f"{len(missing)} missing or empty of {(dates >= OOS_START).sum()} OOS dates.", flush=True)
    oos = daily.loc[daily.index >= OOS_START]
    print(f"{tag} | OOS eligible stock-weeks with a signal: {oos.signal_rows.sum()}/{oos.eligible_rows.sum()}; "
          f"eligible rows on published OOS dates: {oos.loc[oos.files_present, 'eligible_rows'].sum()}",
          flush=True)
    if len(missing):
        print("Missing OOS dates: " + ", ".join(missing.strftime("%Y-%m-%d")), flush=True)
    missing_pre = dates[(dates < OOS_START) & ~dates.isin(files)]
    if len(missing_pre):
        print("Missing pre-cutoff file pairs: " + ", ".join(missing_pre.strftime("%Y-%m-%d")), flush=True)
    if not allow_partial and (len(missing) or len(missing_pre)):
        return 2
    if allow_partial and daily.usable.sum() < 3:
        print("SMOKE requires at least three rebalance dates with eligible signals.", flush=True)
        return 2

    from kmain.analysis import analyze
    from kmain.reporting import publish

    tables, reference = analyze(weekly, panel, daily, monthly, root)
    publish(tables, reference, root, smoke=allow_partial, output_dir=output_dir)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="T5 pre-registered CPU evaluation")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Write only SMOKE-labelled outputs to outputs/main_smoke/")
    parser.add_argument("--output-dir", type=Path, help="Write the report and its artifacts to this directory.")
    args = parser.parse_args()
    sys.exit(run(ROOT, args.allow_partial, args.output_dir))
