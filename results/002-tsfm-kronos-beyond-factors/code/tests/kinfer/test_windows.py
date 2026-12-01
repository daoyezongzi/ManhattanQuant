import pandas as pd
import pytest

from kinfer.windows import Panel


@pytest.fixture
def quotes():
    dates = pd.bdate_range("2024-01-02", periods=94)
    return pd.DataFrame({
        "date": dates,
        "code": "sh.600000",
        "qfq_open": range(100, 194),
        "qfq_high": range(102, 196),
        "qfq_low": range(98, 192),
        "qfq_close": range(101, 195),
        "volume": 2000,
        "amount": 200000,
        "suspended": False,
    })


def test_window_ends_at_rebalance_close_and_excludes_future_rows(quotes):
    panel = Panel(quotes.iloc[::-1], pd.DatetimeIndex(quotes.date))
    day = quotes.date.iloc[90]
    result = panel.window("sh.600000", day)
    assert len(result) == 90
    assert result.date.tolist() == quotes.date.iloc[1:91].tolist()
    assert list(result.columns) == ["date", "open", "high", "low", "close", "volume", "amount"]
    assert result.close.tolist() == quotes.qfq_close.iloc[1:91].tolist()


def test_short_and_suspended_windows_are_skipped_without_backfill(quotes):
    calendar = pd.DatetimeIndex(quotes.date)
    quotes.loc[1, "suspended"] = True
    panel = Panel(quotes, calendar)
    assert panel.window("sh.600000", calendar[88]) is None
    assert panel.window("sh.600000", calendar[90]) is None
    assert panel.window("sh.600000", calendar[-1] + pd.offsets.BDay()) is None
    assert panel.window("sh.600000", calendar[91]).date.iloc[0] == calendar[2]


def test_exchange_calendar_sets_week_ends_and_future_dates(quotes):
    calendar = pd.DatetimeIndex(["2024-04-01", "2024-04-02", "2024-04-03", "2024-04-08", "2024-04-09"])
    panel = Panel(quotes, calendar)
    assert panel.weekly_dates("2024-04-01", "2024-04-08").tolist() == [pd.Timestamp("2024-04-03")]
    assert panel.future_dates("2024-04-02").equals(pd.DatetimeIndex([
        "2024-04-03", "2024-04-08", "2024-04-09", "2024-04-10", "2024-04-11",
    ]))
