from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from kmain.data import coverage, merge_signals, missing_oos, read_signals, study_dates


def test_join_keys_eligibility_and_monthly_denominator():
    dates = pd.DatetimeIndex(["2024-06-28", "2024-07-05", "2024-07-12"], name="date")
    index = pd.MultiIndex.from_product([dates, ["a", "b", "c"]], names=["date", "code"])
    weekly = pd.DataFrame({"eligible": [True, False, True] * 3}, index=index)
    signal = pd.DataFrame({"kronos_ret5": [.4, .1, -.2, .9, np.inf]},
                          index=index[[5, 0, 3, 1, 8]])
    merged = merge_signals(weekly.iloc[::-1], signal)
    assert merged.index.tolist() == index[[0, 2, 3, 5, 6, 8]].tolist()
    np.testing.assert_allclose(merged.kronos_ret5, [.1, np.nan, -.2, .4, np.nan, np.nan],
                               equal_nan=True)
    daily, monthly = coverage(merged, dates, dates)
    assert missing_oos(daily).equals(dates[-1:])
    assert monthly.loc["2024-07", "eligible_rows"] == 4
    assert monthly.loc["2024-07", "usable_dates"] == 1
    assert monthly.loc["2024-07", "coverage"] == .5
    with pytest.raises(pd.errors.MergeError):
        merge_signals(weekly, pd.concat([signal, signal.iloc[:1]]))


def test_only_published_pairs_count_and_calendar_uses_last_session(tmp_path):
    calendar = pd.DatetimeIndex(["2024-07-04", "2024-07-05", "2024-07-11", "2024-07-19"])
    dates = study_dates(calendar)
    assert dates.tolist() == list(calendar[[1, 2, 3]])
    first = pd.DataFrame({"date": dates[:1], "code": ["a"], "kronos_ret5": [.3]})
    first.to_parquet(tmp_path / "2024-07-05.parquet")
    first.assign(date=dates[1]).to_parquet(tmp_path / "2024-07-11.parquet")
    samples = pd.DataFrame({"date": dates[:1], "code": ["a"], "sample_id": [0], "pred_close_h5": [10.]})
    samples.to_parquet(tmp_path / "2024-07-05.samples.parquet")
    samples.assign(date=dates[2]).to_parquet(tmp_path / "2024-07-19.samples.parquet")
    signals, present = read_signals(tmp_path, dates)
    assert present.equals(dates[:1])
    assert signals.loc[(dates[0], "a"), "kronos_ret5"] == .3
    first.assign(date=dates[1]).to_parquet(tmp_path / "2024-07-05.parquet")
    with pytest.raises(ValueError, match="日期"):
        read_signals(tmp_path, dates)


@pytest.mark.parametrize("missing", [0, 3])
def test_cli_requires_date_pairs_in_both_windows(tmp_path, capsys, missing):
    market = tmp_path / "data" / "clean"
    market.mkdir(parents=True)
    dates = pd.date_range("2024-06-28", periods=4, freq="W-FRI")
    pd.DataFrame({"date": dates}).to_parquet(market / "market_daily_csi800_plutus.parquet")
    index = pd.MultiIndex.from_product([dates, ["a"]], names=["date", "code"])
    pd.DataFrame({"eligible": True}, index=index).to_parquet(market / "factors_weekly_plutus.parquet")
    forecasts = tmp_path / "outputs" / "kronos" / "small"
    forecasts.mkdir(parents=True)
    for date in dates.delete(missing):
        frame = pd.DataFrame({"date": [date], "code": ["a"], "kronos_ret5": [.1]})
        frame.to_parquet(forecasts / f"{date:%Y-%m-%d}.parquet")
        frame.assign(sample_id=0, pred_close_h5=11.).to_parquet(forecasts / f"{date:%Y-%m-%d}.samples.parquet")
    run = run_path(str(Path(__file__).resolve().parents[2] / "scripts/run_main.py"))["run"]
    assert run(tmp_path) == 2
    assert dates[missing].strftime("%Y-%m-%d") in capsys.readouterr().out
    assert not (tmp_path / "outputs/main").exists()
    assert not (tmp_path / "REPORT_T5.md").exists()
