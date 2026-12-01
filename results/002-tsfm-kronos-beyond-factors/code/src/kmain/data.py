from pathlib import Path

import numpy as np
import pandas as pd


START = pd.Timestamp("2023-01-06")
OOS_START = pd.Timestamp("2024-07-05")
END = pd.Timestamp("2026-08-07")
KEYS = ["date", "code"]


def study_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    days = calendar.sort_values().to_series()
    weekly = pd.DatetimeIndex(days.groupby(days.dt.to_period("W-SUN")).last(), name="date")
    return weekly[(weekly >= START) & (weekly <= END)]


def read_signals(directory: Path, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    frames, complete = [], []
    for date in dates:
        stem = date.strftime("%Y-%m-%d")
        summary = directory / f"{stem}.parquet"
        samples = directory / f"{stem}.samples.parquet"
        # 推理程序最后以原子替换发布汇总文件。
        if not summary.is_file() or not samples.is_file():
            continue
        frame = pd.read_parquet(summary, columns=[*KEYS, "kronos_ret5"])
        if not frame["date"].eq(date).all():
            raise ValueError(f"{summary} 中的日期与文件名不一致")
        frames.append(frame)
        complete.append(date)
    signals = (pd.concat(frames, ignore_index=True) if frames
               else pd.DataFrame(columns=[*KEYS, "kronos_ret5"]))
    return signals.set_index(KEYS, verify_integrity=True), pd.DatetimeIndex(complete, name="date")


def merge_signals(weekly: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    for frame in (weekly, signals):
        if frame.index.names != KEYS or frame.index.to_frame(index=False).isna().any().any():
            raise ValueError("需要完整的 (date, code) 主键")
    if not weekly.index.is_unique:
        raise ValueError("周度因子主键重复")
    eligible = weekly.loc[weekly["eligible"]]
    signal = signals[["kronos_ret5"]].astype(float).replace([np.inf, -np.inf], np.nan)
    return eligible.join(signal, how="left", validate="one_to_one").sort_index()


def coverage(merged: pd.DataFrame, expected: pd.DatetimeIndex, complete: pd.DatetimeIndex):
    daily = merged.groupby(level="date")["kronos_ret5"].agg(eligible_rows="size", signal_rows="count")
    daily = daily.reindex(expected)
    if daily["eligible_rows"].isna().any():
        raise ValueError(f"缺少周度资格数据 {daily.index[daily.eligible_rows.isna()].tolist()}")
    daily["files_present"] = daily.index.isin(complete)
    daily["coverage"] = daily.signal_rows / daily.eligible_rows
    daily["usable"] = daily.files_present & daily.signal_rows.gt(0)
    monthly = daily.groupby(daily.index.to_period("M")).agg(
        expected_dates=("files_present", "size"), present_dates=("files_present", "sum"),
        usable_dates=("usable", "sum"), eligible_rows=("eligible_rows", "sum"),
        signal_rows=("signal_rows", "sum"))
    monthly.index.name = "month"
    monthly["coverage"] = monthly.signal_rows / monthly.eligible_rows
    return daily, monthly


def missing_oos(daily: pd.DataFrame) -> pd.DatetimeIndex:
    return daily.index[(daily.index >= OOS_START) & ~daily.usable]
