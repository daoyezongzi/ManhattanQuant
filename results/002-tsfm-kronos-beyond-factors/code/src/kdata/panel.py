import numpy as np
import pandas as pd


def limit_flags(frame):
    code = frame.code
    growth = code.str.startswith("sz.30") & frame.date.ge("2020-08-24")
    rate = np.select([frame.is_st, growth | code.str.startswith(("sh.688", "sh.689"))],
                     [5, 20], default=10)
    # 不复权的前收盘价换算为分，整数运算按四舍五入取整。
    cents = (frame.preclose * 100).round()
    close = (frame.close * 100).round()
    trading = ~frame.suspended & cents.gt(0)
    up = ((cents * (100 + rate) + 50) // 100).clip(lower=cents + 1)
    down = ((cents * (100 - rate) + 50) // 100).clip(upper=cents - 1)
    return trading & close.eq(up), trading & close.eq(down)


def clean_stock(raw, qfq, meta):
    keys = ["date", "code"]
    prices = ["open", "high", "low", "close", "preclose"]
    adjusted = qfq[keys + prices].rename(columns={p: f"qfq_{p}" for p in prices})
    frame = raw.merge(adjusted, on=keys, how="outer", indicator=True, validate="one_to_one")
    if not frame.pop("_merge").eq("both").all():
        raise ValueError(f"{meta.code} 的两种行情日期不一致")
    frame["date"] = pd.to_datetime(frame.date)
    frame = frame.sort_values("date").reset_index(drop=True)
    for col in frame.columns.difference(keys):
        frame[col] = pd.to_numeric(frame[col].replace("", pd.NA)).astype("float64")
    for col in ["ipoDate", "outDate"]:
        frame[col] = pd.Series(getattr(meta, col), index=frame.index, dtype="datetime64[ns]")
    for col in ["industry", "industryClassification", "updateDate"]:
        frame[col] = pd.Series(getattr(meta, col), index=frame.index, dtype="string")
    frame["days_listed"] = (frame.date - frame.ipoDate).dt.days
    frame["is_st"] = frame.isST.eq(1)
    frame["suspended"] = frame.tradestatus.eq(0)
    frame["limit_up"], frame["limit_down"] = limit_flags(frame)
    frame["ret"] = frame.qfq_close.pct_change(fill_method=None)
    float_cap = frame.amount.div(frame.turn.where(frame.turn.gt(0))) * 100
    frame["float_mcap_20d"] = float_cap.rolling(20, min_periods=1).mean()
    return frame
