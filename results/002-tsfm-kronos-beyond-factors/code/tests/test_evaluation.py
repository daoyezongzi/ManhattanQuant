import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.stats import norm

import kreval as ev


FACTORS = ["value", "size", "momentum", "quality"]
PREMIA = np.array([.02, -.01, .008, .012])


@pytest.fixture(scope="module")
def planted():
    rng = np.random.default_rng(2026)
    index = pd.MultiIndex.from_product([pd.date_range("2020-01-03", periods=120, freq="W-FRI"),
                                        range(800)], names=["date", "code"])
    x = rng.uniform(-1, 1, (len(index), 4))
    z, error, noise_a, noise_b, noise_c = rng.normal(size=(5, len(index)))
    panel = pd.DataFrame(x, index=index, columns=FACTORS)
    exposure = x @ PREMIA
    panel["fwd_ret"] = exposure + .012*z + .05*error
    panel["A"] = z + noise_a
    panel["C"] = noise_c
    panel["B"] = exposure / .02 + noise_c
    panel["B_independent"] = exposure / .02 + noise_b
    return panel


@pytest.mark.parametrize("signal", ["A", "B", "C"])
def test_planted_signals(planted, signal):
    raw = ev.newey_west_mean_test(ev.ic_series(planted, signal, "fwd_ret"))
    resid = ev.residualize(planted, signal, FACTORS)
    adjusted = ev.newey_west_mean_test(ev.ic_series(planted.assign(resid=resid), "resid", "fwd_ret"))
    assert raw["n"] == adjusted["n"] == 120
    if signal == "A":
        assert adjusted["t"] > 3
    elif signal == "B":
        assert raw["mean"] > 0 and raw["t"] > 3 and abs(adjusted["t"]) < 2
    else:
        assert abs(raw["t"]) < 2 and abs(adjusted["t"]) < 2


@pytest.mark.parametrize("winsorize", [True, False])
def test_orthogonality(planted, winsorize):
    data = planted.assign(industry=planted.index.get_level_values("code") % 6)
    residual = ev.residualize(data, "B", FACTORS, "industry", winsorize=winsorize, zscore=winsorize)
    for _, group in data.assign(residual=residual).groupby(level="date"):
        x = group[FACTORS]
        if winsorize:
            x = x.clip(x.quantile(.01), x.quantile(.99), axis=1)
        assert x.corrwith(group.residual).abs().max() < 1e-8
        assert group.groupby("industry").residual.mean().abs().max() < 1e-10


def test_independent_factor_signal_against_ols(planted):
    residual = ev.residualize(planted, "B_independent", FACTORS)
    for _, group in planted.groupby(level="date"):
        x = group[FACTORS]
        x = x.clip(x.quantile(.01), x.quantile(.99), axis=1)
        reference = sm.OLS(group.B_independent, sm.add_constant(x)).fit()
        np.testing.assert_allclose(residual.loc[group.index], reference.resid, atol=1e-12)


def test_nw_and_spanning():
    rng = np.random.default_rng(39)
    x = rng.normal(size=180)
    for i in range(1, len(x)):
        x[i] += .65*x[i-1]
    series = pd.Series(x)
    fit = sm.OLS(x, np.ones((len(x), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    got = ev.newey_west_mean_test(series.iloc[::-1], 5)
    np.testing.assert_allclose([got[k] for k in ("mean", "se", "t", "p", "n")],
                               [fit.params[0], fit.bse[0], fit.tvalues[0], fit.pvalues[0], len(x)])
    returns = .01 + 1.3*series + rng.normal(0, .2, len(x))
    factors = series.iloc[3:].to_frame("market")
    reference = sm.OLS(returns.iloc[3:], sm.add_constant(factors)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    alpha = ev.spanning_alpha(returns, factors, 5)
    np.testing.assert_allclose([alpha["alpha"], alpha["betas"]["market"], alpha["t"]],
                               [*reference.params, reference.tvalues["const"]])


def test_band_and_cost(planted):
    base = ev.backtest_long_short(planted, "A", "fwd_ret")
    buffered = ev.backtest_long_short(planted, "A", "fwd_ret", band=.04)
    for book in ("long", "ls"):
        assert buffered[f"{book}_turnover"].sum() < base[f"{book}_turnover"].sum()
        np.testing.assert_allclose(buffered[f"{book}_turnover"], buffered[f"{book}_buy"] + buffered[f"{book}_sell"])
        np.testing.assert_allclose(buffered[f"{book}_cost"],
                                   buffered[f"{book}_buy"]*.00125 + buffered[f"{book}_sell"]*.00175)
        np.testing.assert_allclose(buffered[f"{book}_net"], buffered[f"{book}_gross"] - buffered[f"{book}_cost"])


def test_execution_and_ema():
    idx = pd.MultiIndex.from_product([range(4), list("abcd")], names=["date", "code"])
    data = pd.DataFrame({"s": [9, 2, 1, 0, 9, 2, 1, 0, 1, 9, 2, 0, 1, 9, 2, 0],
                         "r": [.1, .2, .3, -.1]*4, "tradable_buy": True, "tradable_sell": True}, index=idx)
    data.loc[(0, "a"), "tradable_buy"] = False
    data.loc[(2, "a"), "tradable_sell"] = False
    result = ev.backtest_long_short(data, "s", "r", top_frac=.25)
    np.testing.assert_allclose(result.long_gross, [0, .1, .1, .2])
    np.testing.assert_allclose(result.ls_gross, [.1, .2, .2, .3])
    np.testing.assert_allclose(result.long_buy, [0, 1, 0, 1])
    np.testing.assert_allclose(result.long_sell, [0, 0, 0, 1])
    smooth = ev.backtest_long_short(data, "s", "r", top_frac=.25, ema_halflife=10)
    assert smooth.long_gross.iloc[-1] == .1
    prefix = ev.backtest_long_short(data.iloc[:-4], "s", "r", top_frac=.25, ema_halflife=10)
    pd.testing.assert_frame_equal(smooth.iloc[:-1], prefix)


def test_ic_coverage_and_leak_guard(planted):
    data = planted.iloc[:830].copy()
    ev.assert_no_lookahead(data)
    data.iloc[-1, data.columns.get_loc("fwd_ret")] = np.nan
    got = ev.ic_series(data, "A", "fwd_ret", method="pearson")
    assert len(got) == 1
    assert got.iloc[0] == pytest.approx(data.iloc[:800].A.corr(data.iloc[:800].fwd_ret))
    with pytest.raises(AssertionError, match="copy"):
        ev.assert_no_lookahead(data.assign(copy=data.fwd_ret))


def test_report_and_fm(planted):
    report = ev.summary_report(planted, "A", "fwd_ret", FACTORS, periods_per_year=12)
    np.testing.assert_allclose(report["fm"].loc[FACTORS, "mean"], PREMIA, atol=.001)
    assert (report["fm"].n == 120).all()
    assert report["residual_ic_test"]["t"] > 3
    portfolios = ev.quantile_portfolios(planted, "A", "fwd_ret")
    np.testing.assert_allclose(report["decile_spread"], portfolios.q10 - portfolios.q1)
    first = planted.iloc[:800].sort_values("A")
    assert portfolios.q1.iloc[0] == pytest.approx(first.fwd_ret.iloc[:80].mean())
    net = ev.backtest_long_short(planted, "A", "fwd_ret").ls_net
    assert report["net_ls_sharpe"] == pytest.approx(net.mean()/net.std()*np.sqrt(12))
    assert ev.min_detectable_ic(.1, 100) == pytest.approx(.01*(norm.ppf(.975)+norm.ppf(.8)))
