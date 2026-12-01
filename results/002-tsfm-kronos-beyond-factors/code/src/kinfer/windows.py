from pathlib import Path

import pandas as pd


LOOKBACK = 90
PRED_LEN = 5
PRICE_COLUMNS = {f"qfq_{name}": name for name in ("open", "high", "low", "close")}
INPUT_COLUMNS = ["date", *PRICE_COLUMNS.values(), "volume", "amount"]
PANEL_COLUMNS = ["date", "code", *PRICE_COLUMNS, "volume", "amount", "suspended"]


def load_calendar(path: Path) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(pd.read_parquet(path, columns=["date"]).date, name=None)
    if dates.hasnans or not dates.is_unique:
        raise ValueError(f"{path} 的交易日缺失或重复")
    return dates.sort_values()


class Panel:
    def __init__(self, panel: pd.DataFrame, calendar: pd.DatetimeIndex):
        self.calendar = calendar.sort_values()
        if self.calendar.empty:
            raise ValueError("交易日历没有交易日")
        ordered = panel[PANEL_COLUMNS].rename(columns=PRICE_COLUMNS).sort_values(["code", "date"])
        if ordered.duplicated(["code", "date"]).any():
            raise ValueError("行情面板中同一股票和日期存在多条记录")
        self.history = {
            code: frame.set_index("date", drop=False)
            for code, frame in ordered.groupby("code", sort=False, observed=True)
        }
        self.codes = tuple(self.history)

    def weekly_dates(self, start, end) -> pd.DatetimeIndex:
        last_days = self.calendar.to_series().groupby(self.calendar.to_period("W-SUN")).last()
        days = pd.DatetimeIndex(last_days)
        return days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]

    def window(self, code: str, date) -> pd.DataFrame | None:
        frame = self.history.get(code)
        if frame is None:
            return None
        day = pd.Timestamp(date)
        stop = frame.index.searchsorted(day, side="right")
        if stop < LOOKBACK or frame.index[stop - 1] != day:
            return None
        recent = frame.iloc[stop - LOOKBACK:stop]
        active = recent.loc[~recent.suspended, INPUT_COLUMNS]
        if len(active) < LOOKBACK:
            return None
        return active.reset_index(drop=True)

    def future_dates(self, date) -> pd.DatetimeIndex:
        day = pd.Timestamp(date)
        start = self.calendar.searchsorted(day, side="right")
        dates = self.calendar[start:start + PRED_LEN]
        remaining = PRED_LEN - len(dates)
        if remaining:
            last = max(day, self.calendar[-1])
            dates = dates.append(pd.bdate_range(last + pd.offsets.BDay(), periods=remaining))
        return dates
