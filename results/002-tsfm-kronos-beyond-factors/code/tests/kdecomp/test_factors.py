import numpy as np
import pandas as pd
from scipy.stats import skew

from kdecomp.factors import NEW_FACTORS, build_new_factors


def _daily_inputs():
    dates = pd.bdate_range("2022-01-03", periods=110)
    days = np.arange(len(dates), dtype=float)
    index_ret = np.sin(days) / 100
    returns = 0.001 + 1.5 * index_ret + np.cos(days / 2) / 300
    close = 25 * np.cumprod(1 + returns)
    daily = pd.DataFrame({
        "date": dates,
        "code": "sh.600001",
        "qfq_close": close,
        "qfq_high": close * 1.01,
        "qfq_low": close * (0.98 + 0.001 * np.sin(days)),
        "volume": 10_000 + days ** 2,
        "ret": returns,
        "suspended": False,
    })
    market = pd.DataFrame({"date": dates, "csi300_ret": index_ret})
    return dates, daily, market


def test_new_factor_definitions_include_rebalance_close():
    dates, daily, market = _daily_inputs()
    t = dates[99]
    row = build_new_factors(daily, market, pd.DatetimeIndex([t])).iloc[0]
    current = daily.iloc[99]
    window = daily.iloc[80:100]
    design = np.column_stack([np.ones(20), market.csi300_ret.iloc[80:100]])
    fitted = design @ np.linalg.lstsq(design, window.ret, rcond=None)[0]
    expected = [
        current.qfq_close / daily.qfq_close.iloc[94] - 1,
        daily.ret.iloc[79:100].max(),
        np.std(window.ret - fitted, ddof=1),
        skew(window.ret, bias=False),
        np.log(window.qfq_high / window.qfq_low).mean(),
        np.corrcoef(window.qfq_close, window.volume)[0, 1],
        current.qfq_close / daily.qfq_close.iloc[10:100].mean() - 1,
    ]
    assert row.index.tolist() == NEW_FACTORS
    np.testing.assert_allclose(row, expected, atol=1e-12)


def test_new_factors_ignore_future_stock_and_market_data():
    dates, daily, market = _daily_inputs()
    t = dates[99]
    rebalances = pd.DatetimeIndex([t, dates[-1]])
    baseline = build_new_factors(daily, market, rebalances).loc[[t]]
    assert baseline.notna().all().all()

    stock_future = daily.date.gt(t)
    daily.loc[stock_future, ["qfq_close", "qfq_high", "qfq_low", "volume", "ret"]] *= 100
    daily.loc[stock_future, "suspended"] = True
    market.loc[market.date.gt(t), "csi300_ret"] = 9.0
    actual = build_new_factors(daily, market, rebalances).loc[[t]]

    pd.testing.assert_frame_equal(actual, baseline)
    truncated = build_new_factors(daily.loc[~stock_future], market.loc[market.date.le(t)],
                                  pd.DatetimeIndex([t]))
    pd.testing.assert_frame_equal(truncated, baseline)


def test_windows_keep_missing_market_sessions_and_dev_requires_active_bars():
    dates, daily, market = _daily_inputs()
    t = dates[99]
    rebalances = pd.DatetimeIndex([t])
    daily.loc[daily.date.eq(dates[50]), "suspended"] = True
    result = build_new_factors(daily, market, rebalances).iloc[0]
    assert pd.isna(result.dev_90)
    assert result.drop("dev_90").notna().all()

    without_session = daily.loc[daily.date.ne(dates[94])]
    result = build_new_factors(without_session, market, rebalances).iloc[0]
    assert result.isna().all()
