import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.stats import norm

from kmain.evaluation import CONTROLS, _ic_test, _spanning, evaluate, headline_backtest, impute_controls


def make_panel():
    rng = np.random.default_rng(749)
    dates = pd.date_range("2024-07-05", periods=32, freq="W-FRI")
    index = pd.MultiIndex.from_product([dates, range(76)], names=["date", "code"])
    panel = pd.DataFrame(rng.normal(size=(len(index), len(CONTROLS))),
                         index=index, columns=CONTROLS)
    panel["ep_neg"] = False
    panel.loc[panel.ep < -1, "ep"] = np.nan
    panel.loc[panel.bp < -2.3, "bp"] = np.nan
    true_signal, residual_noise, noise = rng.normal(size=(3, len(index)))
    panel["fwd_ret_5"] = .016 * true_signal + .003 * panel["size"] + .035 * residual_noise
    panel["kronos_ret5"] = true_signal + rng.normal(size=len(index))
    panel["noise"] = noise
    panel["industry"] = index.get_level_values("code") % 3
    panel["tradable_buy"] = True
    panel["tradable_sell"] = True
    return panel


def test_cross_sectional_imputation_and_binary_indicators():
    data = make_panel().iloc[:152].copy()
    data.loc[data.index[0], ["ep", "size"]] = np.nan
    data.loc[data.index[76], ["ep", "bp"]] = np.nan
    data.loc[data.index[76:], "ep"] += 77.
    filled = impute_controls(data)
    for col in CONTROLS:
        for date, group in data.groupby(level="date"):
            expected = group[col].astype(float).fillna(group[col].astype(float).median())
            np.testing.assert_allclose(filled.loc[date, col], expected)
    for col in ("ep", "bp"):
        np.testing.assert_array_equal(filled[f"{col}_missing"], data[col].isna())


@pytest.fixture(scope="module")
def planted_result():
    panel = make_panel()
    return panel, evaluate(panel)


def test_planted_primary_pipeline(planted_result):
    panel, result = planted_result
    test = result["ic_tests"].set_index("signal").loc["residual"]
    assert test["n"] == 32 and test["t"] > 3 and test["h2"] == "strong"
    r = result["ic_weekly"].residual
    n_eff = len(r) / (1 + 2 * sum(r.autocorr(k) for k in range(1, 5)))
    if n_eff > 0:
        assert test.effective_n == pytest.approx(n_eff)
        mde = r.std() * (norm.ppf(.975) + norm.ppf(.8)) / np.sqrt(n_eff)
        assert test.min_detectable_ic == pytest.approx(mde)
    else:
        assert np.isnan(test.effective_n) and np.isnan(test.min_detectable_ic)
    fm = result["fm"].set_index("term")
    assert fm.loc["signal", "n"] == 32
    assert fm.loc["signal", "t"] > 3
    assert fm.loc["ep_neg", "n"] == 0
    assert len(result["backtest"]) == 24
    assert len(result["backtest_weekly"]) == 32 * 12
    assert len(result["deciles_weekly"]) == 32
    assert result["decile_means"].set_index("portfolio").loc["long_short", "mean"] > 0
    spanning = result["spanning"].set_index("model")
    assert spanning.loc["locked", "n"] == 32 and np.isnan(spanning.loc["locked", "alpha"])
    assert np.isfinite(spanning.loc["varying_factors", "alpha"])
    weekly, summary = headline_backtest(result["signals"], panel)
    net = weekly.ls_net
    ls = summary.set_index("book").loc["ls"]
    assert ls.ann_return == pytest.approx((1 + net).prod() ** (52 / len(net)) - 1)
    assert ls.sharpe == pytest.approx(np.sqrt(52) * net.mean() / net.std())
    assert ls.turnover == pytest.approx((weekly.ls_buy + weekly.ls_sell).mean())


def test_independent_noise_does_not_pass():
    panel = make_panel()
    result = evaluate(panel.assign(kronos_ret5=panel.noise))
    test = result["ic_tests"].set_index("signal").loc["residual"]
    assert test["n"] == 32 and abs(test["t"]) < 2 and test["h2"] == "does not pass"


def test_exit_ineligible_holding_with_full_execution_data():
    panel = make_panel().iloc[:152].copy()
    dates = panel.index.unique("date")
    signal = pd.Series(np.tile(np.arange(76.), 2), index=panel.index, name="residual")
    signal = signal.drop((dates[1], 75))
    panel.loc[(dates[1], 75), "tradable_sell"] = False
    weekly, _ = headline_backtest(signal.reset_index(), panel)
    expected = panel.loc[dates[1]].loc[69:75, "fwd_ret_5"].mean()
    assert weekly.loc[1, "long_gross"] == pytest.approx(expected)
    assert weekly.loc[1, "long_sell"] == pytest.approx(0)


@pytest.mark.parametrize(("k", "minimum"), [(3, 30), (10, 33)])
def test_spanning_requires_complete_weeks_and_uses_nw4(k, minimum):
    rng = np.random.default_rng(184)
    dates = pd.date_range("2023-01-06", periods=minimum + 1, freq="W-FRI")
    factors = pd.DataFrame(rng.normal(size=(len(dates), k)), index=dates,
                           columns=[f"factor_{i}" for i in range(k)])
    weekly = pd.DataFrame({"date": dates, "ls_net": rng.normal(size=len(dates))})
    factors.iloc[0, 0] = np.nan
    below, no_betas = _spanning(weekly.iloc[:-1], factors, list(factors))
    assert below.loc[0, "n"] == minimum - 1 and below.loc[0, "min_weeks"] == minimum
    assert below.loc[0, ["alpha", "se", "t", "p"]].isna().all() and no_betas.empty
    assert str(minimum) in below.loc[0, "reason"]
    valid, betas = _spanning(weekly, factors, list(factors))
    assert len(betas) == k and valid.loc[0, "n"] == minimum and valid.loc[0, "nw_lags"] == 4
    fit = sm.OLS(weekly.ls_net.iloc[1:].to_numpy(), sm.add_constant(factors.iloc[1:])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4})
    for column, value in [("alpha", fit.params), ("se", fit.bse), ("t", fit.tvalues), ("p", fit.pvalues)]:
        assert valid.loc[0, column] == pytest.approx(value["const"])


@pytest.mark.parametrize("case", ["nonpositive", "above_n", "ordinary", "undefined"])
def test_mde_fallback_only_for_specified_denominators(case):
    series = pd.Series({"nonpositive": np.cos(np.arange(24) * np.pi / 3),
                        "above_n": np.linspace(0., .5, 6),
                        "ordinary": np.linspace(0., .5, 20),
                        "undefined": [.1, .2, .15]}[case])
    row = _ic_test("residual", series)
    denominator = row["mde_denominator"]
    assert row["mde_fallback_used"] == (case in ("nonpositive", "above_n"))
    if case == "nonpositive":
        assert denominator <= 0 and np.isnan(row["min_detectable_ic"])
    elif case == "above_n":
        assert denominator > len(series)
    elif case == "ordinary":
        assert 0 < denominator <= len(series)
    else:
        assert np.isnan(denominator)
    if denominator > 0:
        locked_n = len(series) / denominator
        assert row["effective_n"] == pytest.approx(locked_n)
        assert row["min_detectable_ic"] == pytest.approx(series.std() * (norm.ppf(.975) + norm.ppf(.8)) / np.sqrt(locked_n))
    if row["mde_fallback_used"]:
        assert row["fallback_effective_n"] == len(series) and row["mde_fallback_reason"]
        assert row["fallback_min_detectable_ic"] == pytest.approx(series.std() * (norm.ppf(.975) + norm.ppf(.8)) / np.sqrt(len(series)))
    else:
        assert np.isnan(row["fallback_effective_n"]) and np.isnan(row["fallback_min_detectable_ic"])
