"""制度事件、窗口与混杂剔除区间。日期来源见 research/DESIGN.md §1。"""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Event:
    name: str
    post_start: pd.Timestamp          # Post 窗口起点
    ann_start: pd.Timestamp | None    # Ann 窗口起点（公告到生效之间），无则 None
    weight_note: str = ""


EVENTS = [
    # E0：两项通知自 2023-10-09 施行；公告的具体日期未核实，因此不设 Ann 窗口。
    Event("E0", pd.Timestamp("2023-10-09"), None),
    # E1：生效日被 9·24 行情污染，主分析以公告日 2024-05-15 作为 Post 起点。
    Event("E1", pd.Timestamp("2024-05-15"), None, "生效日 2024-10-08 只作稳健性"),
    # E2：2025-04-03 公告，2025-07-07 施行。
    Event("E2", pd.Timestamp("2025-07-07"), pd.Timestamp("2025-04-03")),
]

# E3（2026-07-31）事件后只有约 13 周，只作描述，不进入主检验。
E3 = Event("E3", pd.Timestamp("2026-07-31"), None)
E1_EFFECTIVE = Event("E1eff", pd.Timestamp("2024-10-08"), pd.Timestamp("2024-05-15"))

EXCLUDE = [
    (pd.Timestamp("2024-01-15"), pd.Timestamp("2024-03-08")),   # 小微盘踩踏与灵均事件
    (pd.Timestamp("2024-09-24"), pd.Timestamp("2024-10-31")),   # 9·24 政策行情
    (pd.Timestamp("2025-04-03"), pd.Timestamp("2025-04-30")),   # 关税冲击
]

HALF_WINDOW_WEEKS = 26
EXPOSURE_WINDOW = (pd.Timestamp("2022-07-01"), pd.Timestamp("2023-06-30"))
# 置换安慰剂：伪事件的整个 ±26 周窗口都必须落在这个区间内（早于 E0 公告）。
PLACEBO_RANGE = (pd.Timestamp("2019-07-01"), pd.Timestamp("2023-08-31"))


def excluded(dates: pd.DatetimeIndex) -> pd.Series:
    mask = pd.Series(False, index=dates)
    for lo, hi in EXCLUDE:
        mask |= (dates >= lo) & (dates <= hi)
    return mask


def window_design(dates: pd.DatetimeIndex, event: Event, half_weeks: int = HALF_WINDOW_WEEKS,
                  drop_excluded: bool = True) -> pd.DataFrame:
    """返回窗口内周的 Post / Ann 哑变量；窗口为 Post 起点前后各 half_weeks 周。"""
    lo = event.post_start - pd.Timedelta(weeks=half_weeks)
    hi = event.post_start + pd.Timedelta(weeks=half_weeks)
    keep = (dates >= lo) & (dates < hi)
    if drop_excluded:
        keep &= ~excluded(dates).to_numpy()
    sel = dates[keep]
    out = pd.DataFrame(index=sel)
    out["post"] = (sel >= event.post_start).astype(float)
    if event.ann_start is not None:
        out["ann"] = ((sel >= event.ann_start) & (sel < event.post_start)).astype(float)
    return out
