import numpy as np
import pandas as pd

from themis.events import EVENTS, window_design, excluded
from themis.inference import (event_effects, fm_slopes, holm, hac_post, placebo_distribution,
                              placebo_p, diff_series)


def _weekly(seed=0, n=400, weeks=None, shift_date="2024-05-15", base=0.002, shift=0.004):
    rng = np.random.default_rng(seed)
    weeks = weeks if weeks is not None else pd.date_range("2019-01-04", "2026-10-30", freq="W-FRI")
    rows = []
    codes = [f"c{i:04d}" for i in range(n)]
    high = set(codes[: n // 2])
    for t in weeks:
        x = rng.standard_normal(n)
        size = rng.standard_normal(n)
        beta = rng.standard_normal(n)
        lam = np.where([c in high for c in codes], base + (shift if t >= pd.Timestamp(shift_date) else 0), base)
        y = lam * x + 0.003 * size + rng.standard_normal(n) * 0.02
        rows.append(pd.DataFrame({"date": t, "code": codes, "fwd_ret": y, "rev_1w": x, "size": size,
                                  "beta_250": beta, "eligible": True}))
    return pd.concat(rows).set_index(["date", "code"]), high


def test_fm_recovers_slope_and_event_shift():
    weekly, high = _weekly()
    lam = fm_slopes(weekly, ["rev_1w"], {"high": high, "low": set(weekly.index.levels[1]) - high})
    D = diff_series(lam)["rev_1w"]
    pre = D[D.index < "2024-05-15"].mean()
    assert abs(pre) < 0.001
    res = event_effects(D)
    e1 = res.set_index("event").loc["E1"]
    assert abs(e1.beta_post - 0.004) < 0.0015
    assert e1.p < 0.01
    # 未植入效应的 E0（E0 窗口 Post 段部分与 E1 后重叠，只检查有限值）
    assert np.isfinite(res.set_index("event").loc["E0"].beta_post)


def test_placebo_null_is_centered_and_real_effect_extreme():
    weekly, high = _weekly(seed=1, n=200)
    lam = fm_slopes(weekly, ["rev_1w"], {"high": high, "low": set(weekly.index.levels[1]) - high})
    D = diff_series(lam)["rev_1w"]
    dist = placebo_distribution(D, n_draws=100)
    assert len(dist) == 100
    assert abs(np.nanmean(dist)) < 0.001
    real = event_effects(D).set_index("event").loc["E1"].beta_post
    assert placebo_p(real, dist) < 0.05


def test_window_and_exclusion():
    dates = pd.date_range("2023-01-06", "2026-10-30", freq="W-FRI")
    d = window_design(dates, EVENTS[1])
    assert d.index.min() >= EVENTS[1].post_start - pd.Timedelta(weeks=26)
    assert not excluded(d.index).any()
    d2 = window_design(dates, EVENTS[2])
    assert {"post", "ann"} <= set(d2.columns)
    assert d2.ann.sum() > 0


def test_holm():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    h = holm(p)
    assert np.isclose(h["a"], 0.03) and np.isclose(h["c"], 0.06) and np.isclose(h["b"], 0.06)
