import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from kdata.source_plutus import dataset_path, read_official_prices
from kmain.robustness import holm_adjust, official_tradability, pre_post_difference, tradability_changes


def test_pre_post_difference_matches_bartlett_covariance():
    rng = np.random.default_rng(317)
    shocks = rng.normal(0, .03, 68)
    ic = shocks.copy()
    for t in range(1, len(ic)):
        ic[t] += .7 * ic[t - 1]
    ic[:30] += .15
    dates = pd.date_range("2023-01-06", periods=len(ic), freq="W-FRI")
    pre = pd.Series(ic[:30], index=dates[:30])
    post = pd.Series(ic[30:], index=dates[30:])
    result = pre_post_difference(pre.iloc[::-1], post.iloc[::-1])

    # 均值差对两个时期观测的权重分别为 1/n_pre 和 -1/n_post。
    scores = np.r_[(pre - pre.mean()) / len(pre), -(post - post.mean()) / len(post)]
    variance = scores @ scores
    for lag in range(1, 5):
        variance += 2 * (1 - lag / 5) * (scores[lag:] @ scores[:-lag])
    delta = pre.mean() - post.mean()
    se = np.sqrt(variance)
    np.testing.assert_allclose([result["difference"], result["se"], result["t"], result["p"]],
                               [delta, se, delta / se, 2 * norm.sf(abs(delta / se))])
    assert result["n_pre"] == len(pre) and result["n_post"] == len(post)
    assert np.isnan(pre_post_difference(pre.iloc[:0], post)["t"])
    with pytest.raises(ValueError, match="precede"):
        pre_post_difference(post, pre)


def test_holm_adjustment_preserves_unavailable_specs_and_row_order():
    p = pd.Series([.049, np.nan, .004, .03], index=list("zabc"))
    corrected = holm_adjust(p)
    assert corrected.index.equals(p.index)
    np.testing.assert_allclose(corrected, [.06, np.nan, .012, .06], equal_nan=True)


def test_official_limits_use_next_session_and_prefer_successor_code(tmp_path, monkeypatch):
    friday, tuesday, next_friday, monday = pd.to_datetime(["2025-02-07", "2025-02-11", "2025-02-14", "2025-02-17"])
    codes = ["sz.302132", "sh.600000", "sz.000001"]
    idx = pd.MultiIndex.from_product([[friday, next_friday], codes], names=["date", "code"])
    dates = [friday, tuesday, next_friday, monday]
    bars = pd.MultiIndex.from_product([dates, codes], names=idx.names).to_frame(index=False)
    bars = bars.assign(open=11., preclose=10., qfq_open=3.3, outDate=pd.NaT, suspended=False)
    bars.loc[bars.code.eq("sz.000001"), "suspended"] = True
    bars.loc[bars.code.eq("sh.600000") & bars.date.eq(monday), "open"] = 9.
    def quotes(day, symbols, upper, lower):
        return pd.DataFrame(dict(trade_date=day.date(), ticker=symbols, pre_close=10.,
                                 up_limit=upper, down_limit=lower))

    monkeypatch.setenv("PLUTUS_ROOT", str(tmp_path))
    directory = tmp_path / "finData" / "cn_ashare" / "daily"
    directory.mkdir(parents=True)
    pd.concat([
        quotes(tuesday, ["300114.SZ", "600000.SH"], [11., 12.], [9., 8.]),
        quotes(monday, ["302132.SZ", "300114.SZ", "600000.SH"], [12., 11., 11.], [8., 9., 9.]),
    ]).to_parquet(directory / "2025.parquet", index=False)
    official_prices = read_official_prices(dataset_path(), friday, monday, codes)
    flags = official_tradability(idx, bars, official_prices)
    assert flags.index.equals(idx)
    assert flags.tradable_buy.tolist() == [False, True, False, True, True, False]
    assert flags.tradable_sell.tolist() == [True, True, False, True, False, False]

    weekly = flags.copy()
    weekly["eligible"] = ~weekly.index.get_level_values("code").isin(["sz.000001"])
    weekly.loc[(friday, "sz.302132"), "tradable_buy"] = True
    weekly.loc[(friday, "sz.000001"), "tradable_sell"] = True
    stats = tradability_changes(weekly, flags, {"study": True, "later": idx.get_level_values("date") >= next_friday})
    assert stats.eligible_rows.tolist() == [4, 2]
    assert stats.changed_rows.tolist() == [1, 0]
    assert stats.changed_share.tolist() == [.25, 0.]
