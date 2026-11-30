import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent / "out"
NEAR_ZERO = 0.001
HISTORY_DAYS = 60
PCA_WEEKS = 13


def load_predictions(root, dates_from):
    columns = ["date", "code", "pred_close_mean_h5", "kronos_ret5", "kronos_ret5_std"]
    if dates_from is None:
        files = sorted(path for path in root.glob("*.parquet")
                       if ".samples." not in path.name and path.with_suffix(".samples.parquet").is_file())
    else:
        dates = pd.read_csv(dates_from, usecols=["date"]).date
        if not dates.is_unique:
            raise ValueError("Duplicate as-of dates in the forecast snapshot")
        files = sorted(root / f"{date}.parquet" for date in dates)
    if not files or not all(path.is_file() and path.with_suffix(".samples.parquet").is_file() for path in files):
        raise ValueError("Kronos summary and sample files must pair by date")
    groups = {}
    for path in files:
        date = pd.Timestamp(path.stem)
        frame = pd.read_parquet(path, columns=columns).set_index("code", verify_integrity=True)
        if not frame["date"].eq(date).all() or not np.isfinite(frame[columns[2:]]).all().all():
            raise ValueError(f"Invalid forecast summary: {path.name}")
        groups[date] = frame.drop(columns="date")
    return groups


def historical_measures(root, dates, tickers):
    calendar = pd.read_parquet(root / "reference" / "trade_calendar.parquet")
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.eq(1), "trade_date"], format="%Y%m%d"))
    sessions = sessions.sort_values()
    first = sessions.get_loc(dates[0]) - HISTORY_DAYS
    end = sessions.get_loc(dates[-1])
    if first < 0:
        raise ValueError("Plutus calendar has insufficient pre-sample history")
    sessions = sessions[first:end + 1]
    columns = ["trade_date", "ticker", "close", "adj_factor", "is_suspended"]
    frames = [
        pd.read_parquet(
            root / "daily" / f"{year}.parquet",
            columns=columns,
            filters=[("trade_date", ">=", sessions[0].date()), ("trade_date", "<=", sessions[-1].date())],
        )
        for year in range(sessions[0].year, sessions[-1].year + 1)
    ]
    history = pd.concat(frames, ignore_index=True)
    history = history.loc[history.ticker.isin(tickers)].copy()
    history["trade_date"] = pd.to_datetime(history["trade_date"])
    adjusted = history.close * history.adj_factor
    traded = ~history.is_suspended
    if not (np.isfinite(adjusted[traded]) & adjusted[traded].gt(0)).all():
        raise ValueError("Invalid adjusted close on a trading row")
    history["adjusted"] = adjusted.where(traded)
    closes = history.pivot(index="trade_date", columns="ticker", values="adjusted").reindex(sessions)
    suspended = history.pivot(index="trade_date", columns="ticker", values="is_suspended").reindex(sessions).eq(True)
    marked = closes.ffill().where(closes.notna() | suspended)
    returns = marked.pct_change(fill_method=None)
    trailing5 = (marked / marked.shift(5) - 1).where(closes.notna())
    volatility = returns.rolling(HISTORY_DAYS).std().where(closes.notna())
    return trailing5.loc[dates], volatility.loc[dates], calendar


def pca_measures(matrix):
    centered = matrix - matrix.mean(axis=0)
    eigenvalues = np.linalg.svd(centered, compute_uv=False) ** 2
    weights = eigenvalues / eigenvalues.sum()
    return weights[0], weights[:3].sum(), 1 / np.sum(weights ** 2)


def path_returns(path, date, frame):
    samples = pd.read_parquet(path, columns=["date", "code", "sample_id", "pred_close_h5"])
    close_paths = samples.pivot(index="code", columns="sample_id", values="pred_close_h5").sort_index()
    if (not samples.date.eq(date).all() or not close_paths.index.equals(frame.index.sort_values())
            or close_paths.columns.tolist() != list(range(10)) or not np.isfinite(close_paths).all().all()):
        raise ValueError(f"Invalid forecast paths: {path.name}")
    aligned = frame.loc[close_paths.index]
    anchor = aligned.pred_close_mean_h5 / (1 + aligned.kronos_ret5)
    returns = close_paths.to_numpy(dtype=np.float64) / anchor.to_numpy()[:, None] - 1
    np.testing.assert_allclose(returns.mean(axis=1), aligned.kronos_ret5, atol=1e-12)
    np.testing.assert_allclose(returns.std(axis=1), aligned.kronos_ret5_std, atol=1e-12)
    return returns


def slope_and_corr(frame, response):
    corr = frame["volatility"].corr(frame[response])
    slope = frame["volatility"].cov(frame[response]) / frame["volatility"].var()
    return corr, slope


def analyze(root, history_root, dates_from):
    forecasts = load_predictions(root, dates_from)
    dates = list(forecasts)
    points = pd.DataFrame({date: frame.kronos_ret5 for date, frame in forecasts.items()})
    codes = points.index.to_series()
    tickers = codes.str[3:] + "." + codes.str[:2].str.upper()
    trailing5, volatility, calendar = historical_measures(history_root, dates, tickers)
    trailing5 = trailing5.T.reindex(tickers).set_axis(codes.index)
    volatility = volatility.T.reindex(tickers).set_axis(codes.index)

    rows = []
    for index, (date, frame) in enumerate(forecasts.items()):
        point = frame.kronos_ret5
        hist = pd.concat([point, trailing5[date].rename("trailing5")], axis=1, join="inner").dropna()
        vol = frame.assign(volatility=volatility[date], absolute=point.abs()).dropna()
        forecast_sd = hist.kronos_ret5.std()
        historical_sd = hist.trailing5.std()
        quartiles = hist.quantile([0.25, 0.75])
        iqr = quartiles.loc[0.75] - quartiles.loc[0.25]
        abs_corr, abs_slope = slope_and_corr(vol, "absolute")
        path_corr, path_slope = slope_and_corr(vol, "kronos_ret5_std")
        returns = path_returns(root / f"{date.date()}.samples.parquet", date, frame)
        pc1, pc3, dimension = pca_measures(returns)
        residual_pc1, residual_pc3, residual_dimension = pca_measures(returns - returns.mean(axis=1, keepdims=True))
        row = dict(
            date=date, forecast_n=len(point), amplitude_n=len(hist), volatility_n=len(vol),
            forecast_sd=forecast_sd, historical_sd=historical_sd, amplitude_ratio=forecast_sd / historical_sd,
            amplitude_iqr_ratio=iqr.kronos_ret5 / iqr.trailing5,
            near_zero_n=int(point.abs().lt(NEAR_ZERO).sum()), near_zero_share=point.abs().lt(NEAR_ZERO).mean(),
            abs_corr=abs_corr, abs_slope=abs_slope, path_corr=path_corr, path_slope=path_slope,
            path_pc1=pc1, path_pc3=pc3, path_dimension=dimension,
            residual_pc1=residual_pc1, residual_pc3=residual_pc3, residual_dimension=residual_dimension,
        )
        if index:
            pairs = points.iloc[:, index - 1:index + 1].dropna()
            row.update(gap_days=(date - dates[index - 1]).days, rank_n=len(pairs),
                       rank_corr=pairs.iloc[:, 0].corr(pairs.iloc[:, 1], method="spearman"))
        if index >= PCA_WEEKS - 1:
            window = points.iloc[:, index - PCA_WEEKS + 1:index + 1].dropna()
            rank_matrix = window.rank(pct=True).to_numpy()
            weekly_pc1, weekly_pc3, weekly_dimension = pca_measures(rank_matrix)
            row.update(rolling_n=len(window), weekly_pc1=weekly_pc1,
                       weekly_pc3=weekly_pc3, weekly_dimension=weekly_dimension)
        rows.append(row)
    weekly = pd.DataFrame(rows).set_index("date")
    sessions = pd.to_datetime(calendar.loc[calendar.is_open.eq(1), "trade_date"], format="%Y%m%d")
    sessions = sessions[sessions.between(dates[0], dates[-1])]
    week_ends = sessions.groupby(sessions.dt.to_period("W-FRI")).max()
    week_ids = pd.Series(weekly.index.to_period("W-FRI").asi8, index=weekly.index)
    weekly["rank_corr_adjacent_weeks"] = weekly.rank_corr.where(week_ids.diff().eq(1))
    weekly["rank_corr_seven_days"] = weekly.rank_corr.where(weekly.gap_days.eq(7))
    stats = weekly.describe(percentiles=[0.05, 0.25, 0.50, 0.75, 0.95]).T
    annual = weekly.groupby(weekly.index.year).agg(
        weeks=("amplitude_ratio", "size"), amplitude_median=("amplitude_ratio", "median"),
        near_zero_median=("near_zero_share", "median"), rank_corr_median=("rank_corr", "median"),
    )
    checks = dict(
        first=str(dates[0].date()), last=str(dates[-1].date()),
        expected_trade_weeks=len(week_ends), observed_weeks=len(weekly),
        calendar_friday_origins=sum(date.dayofweek == 4 for date in dates),
        non_week_end_origins=[str(date.date()) for date in dates if date not in set(week_ends)],
        missing_week_ends=len(set(week_ends) - set(dates)),
        total_forecasts=int(weekly.forecast_n.sum()), amplitude_matches=int(weekly.amplitude_n.sum()),
        volatility_matches=int(weekly.volatility_n.sum()),
        near_zero_threshold=NEAR_ZERO, pooled_near_zero=float(weekly.near_zero_n.sum() / weekly.forecast_n.sum()),
        amplitude_below_one=int(weekly.amplitude_ratio.lt(1).sum()),
        amplitude_iqr_below_one=int(weekly.amplitude_iqr_ratio.lt(1).sum()),
        positive_rank_pairs=int(weekly.rank_corr.gt(0).sum()),
        positive_abs_corr_weeks=int(weekly.abs_corr.gt(0).sum()),
        positive_path_corr_weeks=int(weekly.path_corr.gt(0).sum()),
        gap_counts={int(k): int(v) for k, v in weekly.gap_days.value_counts().items()},
        rolling_window=PCA_WEEKS,
    )
    OUT.mkdir(exist_ok=True)
    weekly.to_csv(OUT / "kronos_weekly.csv")
    stats.to_csv(OUT / "kronos_distribution.csv")
    annual.to_csv(OUT / "kronos_annual.csv")
    (OUT / "kronos_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    print(stats.round(5).to_string())
    print(annual.round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aletheia-root", type=Path, required=True)
    parser.add_argument("--dates-from", type=Path)
    args = parser.parse_args()
    analyze(args.aletheia_root / "outputs" / "kronos" / "small",
            Path(os.environ["PLUTUS_ROOT"]) / "finData" / "cn_ashare", args.dates_from)
