"""001 一键复现：从 Plutus finData/cn_ashare 重跑全部结果，并与 expected/ 逐表比对。

用法：python reproduce.py [--plutus D:/Github_Storage/Plutus] [--skip-build]
中间数据写入 code/data/clean/（不进 git），结果写入 code/outputs/。数值比对的容差为相对 1e-6、绝对 1e-9。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
STEPS = ["make_panel.py", "run_analysis.py", "robust_rolling_events.py", "confirm_narrowing.py", "make_figures.py"]
COMPARE = ["mde.csv", "h1.csv", "h2.csv", "h3.csv", "ddd.csv", "robust.csv", "robust_rolling_exposure.csv",
           "narrowing_trend.csv", "narrowing_yearly.csv"]


def compare(name):
    a = pd.read_csv(HERE / "expected" / name)
    b = pd.read_csv(CODE / "outputs" / name)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False, f"形状或列不同 {a.shape} vs {b.shape}"
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]):
            if not np.allclose(a[c], b[c], rtol=1e-6, atol=1e-9, equal_nan=True):
                return False, f"列 {c} 数值不同，最大差 {np.nanmax(np.abs(a[c] - b[c])):.3g}"
        elif not a[c].astype(str).equals(b[c].astype(str)):
            return False, f"列 {c} 取值不同"
    return True, "一致"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plutus", default=os.environ.get("PLUTUS_ROOT", r"D:\Github_Storage\Plutus"))
    ap.add_argument("--skip-build", action="store_true", help="只做比对，不重跑")
    a = ap.parse_args()
    env = {**os.environ, "PLUTUS_ROOT": a.plutus}
    if not a.skip_build:
        for s in STEPS:
            print(f"== {s}", flush=True)
            subprocess.run([sys.executable, str(CODE / "scripts" / s)], cwd=CODE, env=env, check=True)
    ok_all = True
    for name in COMPARE:
        ok, msg = compare(name)
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}")
    print("全部一致" if ok_all else "存在差异，见上")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
