import numpy as np
import pandas as pd

from themis.weekly import build_weekly, exposure, rebalance_dates


def _panel(n_days=320, codes=("a", "b", "c")):
    days = pd.bdate_range("2022-01-03", periods=n_days)
    rng = np.random.default_rng(0)
    rows = []
    for k, c in enumerate(codes):
        close = 10 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
        opn = close * (1 + rng.normal(0, 0.005, n_days))
        rows.append(pd.DataFrame({
            "date": days, "code": c, "qfq_close": close, "qfq_open": opn, "close": close, "open": opn,
            "high": np.maximum(close, opn) * 1.01, "low": np.minimum(close, opn) * 0.99,
            "preclose": np.r_[close[0], close[:-1]], "turn": 1.0 + k, "amount": 1e8,
            "float_mcap_20d": 1e9 * (k + 1), "peTTM": 10.0, "pbMRQ": -1.0, "suspended": False,
            "is_st": False, "days_listed": 1000}))
    p = pd.concat(rows)
    p["ret"] = p.groupby("code").qfq_close.pct_change()
    return p


def test_timing_and_signals():
    p = _panel()
    mkt = p.groupby("date").ret.mean()
    w = build_weekly(p, mkt)
    rb = rebalance_dates(pd.DatetimeIndex(sorted(p.date.unique())))
    t, t_next = rb[60], rb[61]
    days = pd.DatetimeIndex(sorted(p.date.unique()))
    i, j = days.get_loc(t), days.get_loc(t_next)
    a = p[p.code == "a"].set_index("date")
    row = w.loc[(t, "a")]
    assert np.isclose(row.fwd_ret, a.qfq_open.iloc[j + 1] / a.qfq_open.iloc[i + 1] - 1)
    assert np.isclose(row.rev_1w, a.qfq_close.iloc[i] / a.qfq_close.iloc[i - 5] - 1)
    assert np.isclose(row.vol_20, a.ret.iloc[i - 19: i + 1].std(ddof=1))
    assert np.isclose(row.ep, 0.1) and np.isnan(row.bp)
    assert np.isclose(row.max_5, np.sort(a.ret.iloc[i - 19: i + 1].to_numpy())[-5:].mean())
    assert row.eligible


def test_future_data_does_not_change_signal():
    p = _panel()
    mkt = p.groupby("date").ret.mean()
    w1 = build_weekly(p, mkt)
    t = w1.index.get_level_values(0).unique()[50]
    q = p.copy()
    later = q.date > t
    q.loc[later, ["qfq_close", "close"]] *= 1.5
    q["ret"] = q.groupby("code").qfq_close.pct_change()
    w2 = build_weekly(q, q.groupby("date").ret.mean())
    cols = ["rev_1w", "rev_1m", "vol_20", "turn_20", "max_5", "size", "ep"]
    pd.testing.assert_frame_equal(w1.loc[t, cols], w2.loc[t, cols])


def test_suspended_entry_not_eligible():
    p = _panel()
    rb = rebalance_dates(pd.DatetimeIndex(sorted(p.date.unique())))
    days = pd.DatetimeIndex(sorted(p.date.unique()))
    t = rb[40]
    entry = days[days.get_loc(t) + 1]
    p.loc[(p.code == "b") & (p.date == entry), "suspended"] = True
    w = build_weekly(p, p.groupby("date").ret.mean())
    assert not w.loc[(t, "b")].eligible


def test_exposure_groups():
    p = _panel(n_days=600, codes=tuple("abcdef"))
    k = p.code.map({c: i for i, c in enumerate("abcdef")})
    p["float_mcap_20d"] = 1e9 * (6 - k)          # f：换手最高、市值最小
    e = exposure(p, window=(pd.Timestamp("2022-07-01"), pd.Timestamp("2023-06-30")))
    assert e.high.sum() == 3
    assert e.loc["f"].high and not e.loc["a"].high
