import numpy as np
import pandas as pd

from kinfer.windows import LOOKBACK, PRED_LEN

from .data import OOS_START


EXPOSURES = ("rev_1m", "mom_12_1", "vol_20", "close_to_mean90")
QUANTILES = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)


def _five_day_bounds(sessions, codes, daily, official_prices):
    keys = pd.MultiIndex.from_product([sessions, codes], names=["date", "code"])
    quotes = official_prices.reindex(keys)
    prices = quotes[["down_limit", "up_limit"]]
    status = daily.suspended.reindex(keys)
    reference = quotes.pre_close
    valid = (np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
             & np.isfinite(reference) & reference.gt(0))
    multiples = prices.div(reference.where(valid), axis=0)
    multiples.loc[status.isna()] = np.nan
    # 全天停牌不消耗价格变动幅度；交易状态或价格缺失的日期无法估计上、下限。
    multiples.loc[status.eq(True)] = 1.
    return multiples.groupby(level="code").prod(min_count=PRED_LEN) - 1


def forecast_diagnostics(merged: pd.DataFrame, daily: pd.DataFrame,
                         official_prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    columns = ["kronos_ret5", "fwd_ret_5_close", "qfq_close_t", *EXPOSURES[:3]]
    pairs = merged.loc[merged.eligible, columns].replace([np.inf, -np.inf], np.nan)
    pairs = pairs.dropna(subset=["kronos_ret5", "fwd_ret_5_close"]).copy()
    calendar = pd.DatetimeIndex(daily.date.unique()).sort_values()
    codes = pairs.index.get_level_values("code").unique()
    daily = daily.loc[daily.code.isin(codes), ["date", "code", "qfq_close", "suspended"]]
    daily = daily.sort_values(["code", "date"]).set_index(["date", "code"])
    prices = daily.qfq_close.where(daily.suspended.eq(False) & daily.qfq_close.gt(0))
    mean90 = prices.groupby(level="code").rolling(LOOKBACK, min_periods=LOOKBACK).mean().droplevel(0)
    pairs["close_to_mean90"] = pairs.qfq_close_t.div(mean90.reindex(pairs.index)).sub(1)

    rows = []
    for date, cross in pairs.groupby(level="date", sort=True):
        position = calendar.get_loc(date)
        sessions = calendar[position + 1:position + 1 + PRED_LEN]
        if len(sessions) != PRED_LEN:
            raise ValueError(f"Missing five-session calendar after {date:%Y-%m-%d}")
        cross = cross.droplevel("date")
        bounds = _five_day_bounds(sessions, cross.index, daily, official_prices)
        lower = bounds.down_limit.reindex(cross.index)
        upper = bounds.up_limit.reindex(cross.index)
        valid_count = int((lower.notna() & upper.notna()).sum())
        predicted, realized = cross.kronos_ret5, cross.fwd_ret_5_close
        above = int(predicted.gt(upper).sum())
        below = int(predicted.lt(lower).sum())
        row = dict(date=date, pairs=len(cross), forecast_cs_mean=predicted.mean(),
                   forecast_cs_std=predicted.std(), realized_cs_mean=realized.mean(),
                   realized_cs_std=realized.std(), abs_gt_25=int(predicted.abs().gt(.25).sum()),
                   valid_bound_pairs=valid_count, above_upper=above, below_lower=below,
                   outside_bound_share=(above + below) / valid_count if valid_count else np.nan)
        for factor in EXPOSURES:
            values = cross[["kronos_ret5", factor]].dropna()
            row[f"rho_{factor}_pairs"] = len(values)
            row[f"rho_{factor}"] = (values.iloc[:, 0].corr(values[factor], method="spearman")
                                    if len(values) > 1 and values.nunique().min() > 1 else np.nan)
        rows.append(row)
    by_date = pd.DataFrame(rows)
    if by_date.empty:
        raise ValueError("Forecast diagnostics require matched forecast and realized close returns")

    summaries, distributions = [], []
    for scope in ("study", "oos"):
        subset = pairs if scope == "study" else pairs.loc[pairs.index.get_level_values("date") >= OOS_START]
        days = by_date if scope == "study" else by_date.loc[by_date.date >= OOS_START]
        n = len(subset)
        valid = int(days.valid_bound_pairs.sum())
        above, below = int(days.above_upper.sum()), int(days.below_lower.sum())
        summary = dict(scope=scope, dates=len(days), pairs=n, abs_gt_25_share=days.abs_gt_25.sum() / n if n else np.nan,
                       valid_bound_pairs=valid, unscored_bound_pairs=n - valid, above_upper=above, below_lower=below,
                       outside_bound_share=(above + below) / valid if valid else np.nan)
        for factor in EXPOSURES:
            values = days[f"rho_{factor}"]
            summary[f"rho_{factor}"] = values.mean()
            summary[f"rho_{factor}_dates"] = values.count()
        summaries.append(summary)
        for col, cs in (("kronos_ret5", "forecast_cs_std"), ("fwd_ret_5_close", "realized_cs_std")):
            values = subset[col]
            quantiles = values.quantile(np.array(QUANTILES) / 100)
            row = dict(scope=scope, series=col, n=n, mean=values.mean(), std=values.std(),
                       mean_cs_std=days[cs].mean())
            row.update({f"q{q:02d}": value for q, value in zip(QUANTILES, quantiles)})
            distributions.append(row)
    return {"forecast_distribution": pd.DataFrame(distributions), "forecast_diagnostic_dates": by_date,
            "forecast_diagnostic_summary": pd.DataFrame(summaries)}
