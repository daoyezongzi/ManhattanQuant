"""事件时间图：高暴露减低暴露的周度异象斜率差，以及第一阶段指标。输出 outputs/*.png。"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from themis.events import E3, EVENTS, EXCLUDE  # noqa: E402
from themis.inference import diff_series  # noqa: E402
from themis.weekly import QUANT_SIGNALS  # noqa: E402

SURFACE, INK, MUTED, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
                     "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE})


def decorate(ax, label_events):
    for lo, hi in EXCLUDE:
        ax.axvspan(lo, hi, color=GRID, alpha=0.6, lw=0)
    for e in EVENTS + [E3]:
        ax.axvline(e.post_start, color=MUTED, lw=0.8, ls="--")
        if label_events:
            ax.text(e.post_start, 1.0, e.name, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", color=MUTED, fontsize=8)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.grid(axis="y", color=GRID, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def panel_plot(frame, cols, titles, ylabel, fname, scale=1.0, nrows=2):
    ncols = (len(cols) + nrows - 1) // nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.4 * nrows), sharex=True)
    for k, (ax, c) in enumerate(zip(axes.ravel(), cols)):
        s = frame[c].dropna() * scale
        ax.plot(s.index, s.rolling(8, min_periods=4).mean(), color=SERIES, lw=2)
        decorate(ax, label_events=(k < ncols))
        ax.set_title(titles.get(c, c), color=INK, fontsize=9, loc="left", pad=12)
        if k % ncols == 0:
            ax.set_ylabel(ylabel)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / fname, dpi=160)
    plt.close(fig)


def main():
    lam = pd.read_parquet(ROOT / "data/clean/lam_main.parquet")
    D = diff_series(lam)
    D.index = pd.to_datetime(D.index)
    names = {"rev_1w": "1 周反转", "rev_1m": "1 月反转", "turn_20": "20 日换手", "vol_20": "20 日波动",
             "ivol_20": "20 日特质波动", "max_5": "MAX(5)", "amihud_20": "Amihud 非流动性", "size": "规模"}
    panel_plot(D, QUANT_SIGNALS, names, "高−低暴露斜率差（基点/周）", "fig_event_time_D.png", scale=1e4)

    fs = pd.read_parquet(ROOT / "data/clean/first_stage.parquet")
    fs["date"] = pd.to_datetime(fs.date)
    cols = ["como_avg", "cs_spread", "vr5", "ac1"]
    F = pd.DataFrame({m: fs.pivot(index="date", columns="group", values=m).eval("high - low") for m in cols})
    panel_plot(F, cols, {"como_avg": "异象极端组超额联动", "cs_spread": "Corwin–Schultz 价差",
                         "vr5": "|VR(5)−1|", "ac1": "|AC(1)|"}, "高−低暴露差", "fig_first_stage.png", nrows=2)
    print("figures written")


if __name__ == "__main__":
    main()
