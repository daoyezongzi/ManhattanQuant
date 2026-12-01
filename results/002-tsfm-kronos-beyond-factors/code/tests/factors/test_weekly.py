import math

import numpy as np
import pandas as pd
import pytest

from kfactors import build_weekly_factors
from kreval import assert_no_lookahead


CODE = "sh.600001"
SIGNAL_DAY = 259


@pytest.fixture
def daily_inputs():
    dates = pd.bdate_range("2023-01-02", periods=280)
    day = np.arange(len(dates))
    returns = np.where(day % 2 == 0, -.01, .03)
    qfq_close = 10 * np.cumprod(1 + returns)
    panel = pd.DataFrame({
        "date": dates,
        "code": CODE,
        "open": 10.01,
        "close": 10.01,
        "preclose": 10.01,
        "qfq_open": qfq_close / 1.005,
        "qfq_close": qfq_close,
        "peTTM": 8.,
        "pbMRQ": 2.,
        "ret": returns,
        "turn": 2.,
        "amount": 1e8,
        "float_mcap_20d": 5e9,
        "industry": "制造业",
        "is_st": False,
        "days_listed": 350 + day,
        "suspended": False,
        "outDate": pd.NaT,
    })
    market = pd.DataFrame({"date": dates, "csi300_ret": (returns - .01) / 2})
    return panel, market, dates


def test_hand_calculated_factors_and_returns(daily_inputs):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    weekly = build_weekly_factors(panel, market)
    row = weekly.loc[(dates[t], CODE)]

    expected = {
        "size": math.log(5e9),
        "ep": 1 / 8,
        "bp": 1 / 2,
        "mom_12_1": .99**116 * 1.03**115 - 1,
        "rev_1m": .99**10 * 1.03**11 - 1,
        "vol_20": math.sqrt(20 * .02**2 / 19),
        "turn_20": 2.,
        "amihud_20": .02,
        "beta_252": 2.,
        "qfq_close_t": 10 * .99**130 * 1.03**130,
        "fwd_ret_5": .99**2 * 1.03**3 - 1,
        "fwd_ret_5_close": .99**3 * 1.03**2 - 1,
    }
    for name, value in expected.items():
        assert row[name] == pytest.approx(value), name
    assert row.industry == "制造业"
    assert row.days_listed == 350 + t
    assert row.eligible and row.tradable_buy and row.tradable_sell
    assert not row.ep_neg and not row.is_st and not row.suspended_t
    assert not row[["in_csi300", "in_csi500", "in_csi1000", "in_csi800"]].any()
    assert weekly.index.names == ["date", "code"]
    assert weekly.index.is_unique and weekly.index.is_monotonic_increasing
    assert_no_lookahead(weekly.rename(columns={"fwd_ret_5": "fwd_ret"}))


def test_future_perturbation_changes_labels_only(daily_inputs):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    key = (dates[t], CODE)
    original = build_weekly_factors(panel, market).loc[key]
    future = panel.date.gt(dates[t])
    numeric_columns = ["open", "close", "preclose", "qfq_open", "qfq_close", "peTTM",
                       "pbMRQ", "ret", "turn", "amount", "float_mcap_20d", "days_listed"]
    panel.loc[future, numeric_columns] *= 2
    panel.loc[future, ["is_st", "suspended"]] = True
    panel.loc[future, "industry"] = "信息技术"
    market.loc[future, "csi300_ret"] *= -3
    changed = build_weekly_factors(panel, market).loc[key]
    labels = ["fwd_ret_5", "fwd_ret_5_close", "tradable_buy", "tradable_sell"]
    pd.testing.assert_series_equal(original.drop(labels), changed.drop(labels))


@pytest.mark.parametrize("offset", [1, 6])
def test_each_endpoint_open_changes_forward_return(daily_inputs, offset):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    key = (dates[t], CODE)
    original = build_weekly_factors(panel, market).loc[key, "fwd_ret_5"]
    panel.loc[t + offset, "qfq_open"] *= 1.25
    entry = panel.loc[t + 1, "qfq_open"]
    exit_price = panel.loc[t + 6, "qfq_open"]
    changed = build_weekly_factors(panel, market).loc[key, "fwd_ret_5"]
    assert changed == pytest.approx(exit_price / entry - 1)
    assert changed != pytest.approx(original)


def test_market_calendar_uses_short_weeks_and_trading_day_horizons(daily_inputs):
    panel, market, dates = daily_inputs
    friday_holiday = SIGNAL_DAY
    monday_holiday = SIGNAL_DAY + 1
    t = friday_holiday - 1
    removed = [friday_holiday, monday_holiday]
    weekly = build_weekly_factors(panel.drop(removed), market.drop(removed))
    assert dates[friday_holiday] not in weekly.index.get_level_values("date")
    row = weekly.loc[(dates[t], CODE)]
    expected = panel.loc[t + 8, "qfq_open"] / panel.loc[t + 3, "qfq_open"] - 1
    assert row.fwd_ret_5 == pytest.approx(expected)
    assert dates[-1] not in weekly.index.get_level_values("date")


@pytest.mark.parametrize("missing_daily_rows", [False, True])
def test_suspension_at_exit_carries_last_open(daily_inputs, missing_daily_rows):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    expected_open = panel.loc[t + 3, "qfq_open"]
    expected_close = panel.loc[t + 3, "qfq_close"]
    suspended = np.arange(t + 4, t + 7)
    if missing_daily_rows:
        panel = panel.drop(suspended)
    else:
        panel.loc[suspended, "suspended"] = True
        panel.loc[suspended, ["qfq_open", "qfq_close"]] = np.nan
    row = build_weekly_factors(panel, market).loc[(dates[t], CODE)]
    assert row.fwd_ret_5 == pytest.approx(expected_open / panel.loc[t + 1, "qfq_open"] - 1)
    assert row.fwd_ret_5_close == pytest.approx(expected_close / panel.loc[t, "qfq_close"] - 1)


def test_delisting_uses_last_close(daily_inputs):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    panel = panel.iloc[:t + 4].assign(outDate=dates[t + 3])
    row = build_weekly_factors(panel, market).loc[(dates[t], CODE)]
    last_close = panel.loc[t + 3, "qfq_close"]
    assert row.fwd_ret_5 == pytest.approx(last_close / panel.loc[t + 1, "qfq_open"] - 1)
    assert row.fwd_ret_5_close == pytest.approx(last_close / panel.loc[t, "qfq_close"] - 1)


@pytest.mark.parametrize(("code", "is_st", "opening_price", "buy", "sell"), [
    (CODE, False, 11.01, False, True),
    (CODE, False, 9.01, True, False),
    ("sz.300001", False, 11.02, True, True),
    ("sh.688001", False, 12.01, False, True),
    ("sh.688001", True, 10.51, False, True),
])
def test_execution_uses_open_and_board_specific_limits(daily_inputs, code, is_st,
                                                       opening_price, buy, sell):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    panel["code"] = code
    panel.loc[t + 1, ["open", "is_st"]] = [opening_price, is_st]
    row = build_weekly_factors(panel, market).loc[(dates[t], code)]
    assert bool(row.tradable_buy) is buy
    assert bool(row.tradable_sell) is sell


def test_no_entry_after_delisting(daily_inputs):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    panel = panel.iloc[:t + 1].assign(outDate=dates[t])
    row = build_weekly_factors(panel, market).loc[(dates[t], CODE)]
    assert pd.isna(row.fwd_ret_5)
    assert not row.tradable_buy and not row.tradable_sell


def test_suspended_entry_has_return_but_cannot_trade(daily_inputs):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    panel.loc[t + 1, "suspended"] = True
    panel.loc[t + 1, "qfq_open"] = np.nan
    row = build_weekly_factors(panel, market).loc[(dates[t], CODE)]
    expected = panel.loc[t + 6, "qfq_open"] / panel.loc[t, "qfq_open"] - 1
    assert row.fwd_ret_5 == pytest.approx(expected)
    assert not row.tradable_buy and not row.tradable_sell


def test_valuation_and_valid_observation_thresholds(daily_inputs):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    panel.loc[t, ["peTTM", "pbMRQ", "is_st", "days_listed", "suspended"]] = [-3., 0., True, 249, True]
    panel.loc[t - 251:t - 155, "qfq_close"] = np.nan
    panel.loc[t - 140:t - 20, "ret"] = np.nan
    panel.loc[t - 9:t, "ret"] = np.nan
    row = build_weekly_factors(panel, market).loc[(dates[t], CODE)]
    assert row.ep_neg and row.is_st and row.suspended_t and not row.eligible
    assert row.days_listed == 249
    assert row[["ep", "bp", "mom_12_1", "vol_20", "beta_252"]].isna().all()


def test_pit_membership_uses_latest_covered_snapshot(daily_inputs):
    panel, market, dates = daily_inputs
    t = SIGNAL_DAY
    pit = pd.DataFrame({
        "date": [dates[t - 1], dates[t + 4]],
        "code": CODE,
        "in_csi300": [False, True],
        "in_csi500": [True, False],
        "in_csi1000": [False, False],
    })
    weekly = build_weekly_factors(panel, market, pit)
    row = weekly.loc[(dates[t], CODE)]
    assert row.eligible and row.in_csi800 and row.in_csi500 and not row.in_csi300
    later = weekly.loc[(dates[t + 5], CODE)]
    assert not later[["in_csi300", "in_csi500", "in_csi1000", "in_csi800", "eligible"]].any()
    csi300 = build_weekly_factors(panel, market, pit, universe="csi300")
    assert not csi300.loc[(dates[t], CODE), "eligible"]
