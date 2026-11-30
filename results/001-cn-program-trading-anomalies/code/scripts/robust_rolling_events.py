"""稳健性（探索性）：逐年滚动暴露分组（Y 年用 Y-1 年数据）下重做事件检验。输出 outputs/robust_rolling_exposure.csv。"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from themis.inference import diff_series, event_effects, fm_slopes  # noqa: E402
from themis.weekly import QUANT_SIGNALS, exposure  # noqa: E402

CLEAN, OUT = ROOT / "data" / "clean", ROOT / "outputs"


def main():
    panel = pd.read_parquet(CLEAN / "panel_daily.parquet", columns=["date", "code", "turn", "float_mcap_20d", "suspended"])
    weekly = pd.read_parquet(CLEAN / "weekly.parquet")
    parts = []
    for y in range(2020, 2027):
        ex = exposure(panel, (pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y - 1}-12-31")))
        hi = ex.exp >= ex.exp.median()
        g = {"high": set(ex.index[hi]), "low": set(ex.index[~hi])}
        parts.append(fm_slopes(weekly[weekly.index.get_level_values(0).year == y], QUANT_SIGNALS, g))
    D = diff_series(pd.concat(parts, ignore_index=True))
    D.index = pd.to_datetime(D.index)
    rows = []
    for k in QUANT_SIGNALS:
        e = event_effects(D[k])
        e.insert(0, "series", k)
        rows.append(e)
    pd.concat(rows).to_csv(OUT / "robust_rolling_exposure.csv", index=False)
    print("written robust_rolling_exposure.csv")


if __name__ == "__main__":
    main()
