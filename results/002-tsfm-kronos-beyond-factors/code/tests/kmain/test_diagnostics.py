import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from kmain.diagnostics import forecast_diagnostics


def test_matched_distributions_price_bounds_and_rank_correlations():
    sessions = pd.bdate_range("2024-02-01", "2024-07-12")
    dates = pd.to_datetime(["2024-06-28", "2024-07-05"])
    codes = [f"sh.{i}" for i in range(600000, 600005)]
    daily = pd.MultiIndex.from_product([sessions, codes], names=["date", "code"]).to_frame(index=False)
    trends = np.array([.02, -.01, .01, -.03, 0.])
    closes = 12 + np.arange(len(sessions))[:, None] * trends
    daily["qfq_close"] = closes.ravel()
    pause = daily.date.eq(pd.Timestamp("2024-07-01")) & daily.code.eq(codes[2])
    daily["suspended"] = pause
    quote_index = pd.MultiIndex.from_product([sessions[sessions > dates[0]], codes], names=["date", "code"])
    official_prices = pd.DataFrame(dict(pre_close=12., up_limit=13.2, down_limit=10.8), index=quote_index)
    official_prices.loc[(pd.Timestamp("2024-07-01"), [codes[2], codes[3]]), "pre_close"] = np.nan

    idx = pd.MultiIndex.from_product([dates, codes], names=["date", "code"])
    momentum = [1., 2., 3., 4., 5.] * 2
    merged = pd.DataFrame(dict(eligible=True, kronos_ret5=[.60, -.45, .48, .7, .99] * 2,
                               fwd_ret_5_close=[.05, -.01, .12, .02, np.nan, .02, np.nan, .03, -.09, .08],
                               rev_1m=momentum, mom_12_1=momentum[::-1], vol_20=1.,
                               qfq_close_t=closes[sessions.get_indexer(dates)].ravel()), index=idx)
    result = forecast_diagnostics(merged, daily, official_prices)
    distribution = result["forecast_distribution"].set_index(["scope", "series"])
    assert distribution.loc[("study", "kronos_ret5"), "q100"] == .99
    assert distribution.loc[("oos", "fwd_ret_5_close"), "q50"] == pytest.approx(.025)
    daily_stats = result["forecast_diagnostic_dates"].set_index("date")
    first, second = daily_stats.loc[dates[0]], daily_stats.loc[dates[1]]
    assert (first.pairs, first.valid_bound_pairs, first.above_upper, first.below_lower) == (4, 3, 1, 1)
    assert (second.pairs, second.valid_bound_pairs, second.above_upper, second.below_lower) == (4, 4, 2, 0)
    assert first.outside_bound_share == pytest.approx(2 / 3)
    assert first.forecast_cs_std == pytest.approx(np.std([.6, -.45, .48, .7], ddof=1))
    assert (first.rho_close_to_mean90_pairs, second.rho_close_to_mean90_pairs) == (4, 3)
    end = sessions.get_loc(dates[0]) + 1
    distance = closes[end - 1, :4] / closes[end - 90:end, :4].mean(axis=0) - 1
    assert first.rho_close_to_mean90 == pytest.approx(spearmanr([.6, -.45, .48, .7], distance).statistic)
    summary = result["forecast_diagnostic_summary"].set_index("scope")
    assert summary.loc["study", "rho_rev_1m"] == pytest.approx((first.rho_rev_1m + second.rho_rev_1m) / 2)
    assert summary.loc["study", "rho_vol_20_dates"] == 0
    assert summary.loc["study", "outside_bound_share"] == pytest.approx(4 / 7)
    assert summary.loc["study", "unscored_bound_pairs"] == 1
