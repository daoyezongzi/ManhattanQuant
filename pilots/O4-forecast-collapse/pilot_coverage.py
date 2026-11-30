import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def daily_counts(daily_dir, min_history):
    history = pd.Series(dtype="int64")
    counts = []

    for path in sorted(daily_dir.glob("*.parquet")):
        rows = pd.read_parquet(
            path,
            columns=["trade_date", "ticker", "close", "adj_factor", "is_suspended"],
        )
        rows["trade_date"] = pd.to_datetime(rows["trade_date"])
        rows = rows.sort_values("trade_date")
        if rows.duplicated(["trade_date", "ticker"]).any():
            raise ValueError(f"交易日与股票代码重复：{path.name}")

        rows["trading"] = ~rows["is_suspended"]
        rows["valid_close"] = (
            rows["trading"]
            & np.isfinite(rows["close"])
            & rows["close"].gt(0)
            & np.isfinite(rows["adj_factor"])
            & rows["adj_factor"].gt(0)
        )
        observed = rows.groupby("ticker", sort=False)["valid_close"]
        observed_to_date = observed.cumsum() + rows["ticker"].map(history).fillna(0)
        rows["eligible"] = rows["valid_close"] & observed_to_date.ge(min_history)
        history = history.add(observed.sum(), fill_value=0).astype("int64")

        counts.append(
            rows.groupby("trade_date").agg(
                listed=("ticker", "size"),
                trading=("trading", "sum"),
                valid_close=("valid_close", "sum"),
                eligible=("eligible", "sum"),
            )
        )

    return pd.concat(counts, verify_integrity=True).sort_index(), len(history)


def distribution(values):
    return {
        "min": int(values.min()),
        "median": float(values.median()),
        "max": int(values.max()),
        "sum": int(values.sum()),
    }


def summarize(rows, batch_size):
    eligible_rows = rows.loc[rows["eligible"].gt(0)]
    return {
        "weeks": len(rows),
        "first_origin": rows.index.min().date().isoformat(),
        "last_origin": rows.index.max().date().isoformat(),
        "listed": distribution(rows["listed"]),
        "trading": distribution(rows["trading"]),
        "valid_close": distribution(rows["valid_close"]),
        "eligible_weeks": len(eligible_rows),
        "first_eligible_origin": eligible_rows.index.min().date().isoformat(),
        "eligible_on_nonempty_weeks": distribution(eligible_rows["eligible"]),
        "eligible_batches_by_origin": int(
            ((eligible_rows["eligible"] + batch_size - 1) // batch_size).sum()
        ),
    }


def main():
    out = Path(__file__).resolve().parent / "out"
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-history", type=int, default=61)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--kronos-weekly", type=Path, default=out / "kronos_weekly.csv")
    args = parser.parse_args()

    data = Path(os.environ["PLUTUS_ROOT"]) / "finData" / "cn_ashare"
    dates = pd.DatetimeIndex(
        pd.read_csv(args.kronos_weekly, usecols=["date"], parse_dates=["date"])["date"]
    )
    if dates.has_duplicates:
        raise ValueError("Kronos 周度结果包含重复预测日期")

    daily, unique_tickers = daily_counts(data / "daily", args.min_history)
    quality = pd.read_csv(
        data / "quality" / "coverage_by_date.csv", index_col="trade_date", parse_dates=True
    ).sort_index()
    pd.testing.assert_frame_equal(daily[["listed", "trading"]], quality[["listed", "trading"]])
    calendar = pd.read_parquet(data / "reference" / "trade_calendar.parquet")
    open_dates = pd.DatetimeIndex(
        pd.to_datetime(calendar.loc[calendar["is_open"].eq(1), "trade_date"], format="%Y%m%d"),
        name="trade_date",
    ).sort_values()
    pd.testing.assert_index_equal(daily.index, open_dates)

    daily["week_ending"] = daily.index.to_period("W-FRI").end_time.normalize()
    daily["is_friday"] = daily.index.dayofweek == 4
    daily["kronos_origin"] = daily.index.isin(dates)
    daily["week_last_session"] = ~daily["week_ending"].duplicated(keep="last")

    train_end = pd.Timestamp("2021-12-31")
    horizon = 5
    train_sessions = open_dates[open_dates <= train_end]
    last_train_origin = train_sessions[-horizon - 1]
    weekly = daily.loc[daily["week_last_session"] | daily["kronos_origin"]].copy()
    weekly["train_origin"] = weekly["week_last_session"] & (weekly.index <= last_train_origin)
    nominal_fridays = pd.date_range("2019-01-01", "2026-12-31", freq="W-FRI")
    nominal_stock_count = 5000
    summary = {
        "first_daily_session": daily.index.min().date().isoformat(),
        "last_daily_session": daily.index.max().date().isoformat(),
        "daily_sessions": len(daily),
        "daily_rows": int(daily["listed"].sum()),
        "unique_tickers": unique_tickers,
        "days_matching_quality_and_trade_calendar": len(daily),
        "trading_observations_failing_price_or_factor_check": int(
            (daily["trading"] - daily["valid_close"]).sum()
        ),
        "min_history": args.min_history,
        "batch_size": args.batch_size,
        "horizon_sessions": horizon,
        "train_window_end": train_end.date().isoformat(),
        "nominal_full_year_fridays": len(nominal_fridays),
        "nominal_stocks_per_friday": nominal_stock_count,
        "nominal_inference_examples": len(nominal_fridays) * nominal_stock_count,
        "kronos_origins_without_session": dates.difference(daily.index).strftime("%Y-%m-%d").tolist(),
        "weekly": summarize(weekly.loc[weekly["week_last_session"]], args.batch_size),
        "friday": summarize(weekly.loc[weekly["is_friday"]], args.batch_size),
        "kronos_origins": summarize(weekly.loc[weekly["kronos_origin"]], args.batch_size),
        "train": summarize(weekly.loc[weekly["train_origin"]], args.batch_size),
    }

    out.mkdir(exist_ok=True)
    weekly.to_csv(out / "coverage_weekly.csv")
    payload = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (out / "coverage_summary.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
