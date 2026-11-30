"""按 research/PREREG.md 执行主检验与稳健性检验，结果写入 outputs/。

用法：python scripts/run_analysis.py [--stage weekly|lam|first|tests|all]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from themis.events import E1_EFFECTIVE, E3, EVENTS, Event  # noqa: E402
from themis.inference import (diff_series, event_effects, fm_slopes, holm, mde,  # noqa: E402
                              placebo_distribution, placebo_p, pooled_placebo_p)
from themis.weekly import (ALL_SIGNALS, QUANT_SIGNALS, VALUE_SIGNALS, build_weekly,  # noqa: E402
                           exposure, first_stage)

import os  # noqa: E402

CLEAN = Path(os.environ.get("THEMIS_CLEAN", ROOT / "data" / "clean"))
OUT = Path(os.environ.get("THEMIS_OUT", ROOT / "outputs"))
OUT.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load():
    panel = pd.read_parquet(CLEAN / "panel_daily.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    market = pd.read_parquet(CLEAN / "market_daily.parquet")
    market["date"] = pd.to_datetime(market["date"])
    mret = market.set_index("date")["equal_weight_ret"]
    return panel, mret


def stage_weekly():
    panel, mret = load()
    log(f"panel rows={len(panel):,} codes={panel.code.nunique():,}")
    weekly = build_weekly(panel, mret)
    weekly.to_parquet(CLEAN / "weekly.parquet")
    expo = exposure(panel)
    expo.to_parquet(CLEAN / "exposure.parquet")
    log(f"weekly rows={len(weekly):,} eligible={int(weekly.eligible.sum()):,} exposure stocks={len(expo):,}")


def groups_from(expo, col="exp"):
    hi = expo[col] >= expo[col].median()
    return {"high": set(expo.index[hi]), "low": set(expo.index[~hi])}


def stage_lam():
    weekly = pd.read_parquet(CLEAN / "weekly.parquet")
    expo = pd.read_parquet(CLEAN / "exposure.parquet")
    for name, col in (("main", "exp"), ("turn", "exp_turn"), ("small", "exp_small")):
        lam = fm_slopes(weekly, ALL_SIGNALS, groups_from(expo, col))
        lam.to_parquet(CLEAN / f"lam_{name}.parquet")
        log(f"lam_{name} rows={len(lam):,}")


def stage_first():
    panel, mret = load()
    weekly = pd.read_parquet(CLEAN / "weekly.parquet")
    expo = pd.read_parquet(CLEAN / "exposure.parquet")
    fs = first_stage(panel, weekly, mret, expo)
    fs.to_parquet(CLEAN / "first_stage.parquet")
    log(f"first stage rows={len(fs):,}")


def effects_table(series_map: dict, events, placebo=True, drop_excluded=True):
    rows = []
    for name, s in series_map.items():
        eff = event_effects(s, events, drop_excluded=drop_excluded)
        if placebo:
            dist = placebo_distribution(s)
            eff["p_perm"] = [pooled_placebo_p(b, dist) if ev == "pooled" else placebo_p(b, dist)
                             for ev, b in zip(eff.event, eff.beta_post)]
        eff.insert(0, "series", name)
        rows.append(eff)
    return pd.concat(rows, ignore_index=True)


def add_holm(tab, family_col="event"):
    tab["p_holm"] = np.nan
    for _, idx in tab.groupby(family_col).groups.items():
        tab.loc[idx, "p_holm"] = holm(tab.loc[idx, "p"]).to_numpy()
    return tab


def stage_tests():
    lam = pd.read_parquet(CLEAN / "lam_main.parquet")
    fs = pd.read_parquet(CLEAN / "first_stage.parquet")
    fs["date"] = pd.to_datetime(fs["date"])
    D = diff_series(lam)
    D.index = pd.to_datetime(D.index)
    results = {}

    # 功效：事件前 D^k 的 MDE
    pre = D[(D.index >= "2019-07-01") & (D.index <= "2023-06-30")]
    results["mde"] = pd.DataFrame({"signal": D.columns,
                                   "sd_pre": [pre[c].std() for c in D.columns],
                                   "mean_pre": [pre[c].mean() for c in D.columns],
                                   "mde_26v26": [mde(pre[c], 26, 26) for c in D.columns]})

    # H1 第一阶段
    measures = ["como_avg", "cs_spread", "vr5", "ac1", "log_amihud"]
    fw = {m: fs.pivot(index="date", columns="group", values=m) for m in measures}
    fd = {m: (fw[m]["high"] - fw[m]["low"]).dropna() for m in measures}
    h1 = effects_table(fd, EVENTS)
    prim = h1[h1.series.isin(["como_avg", "cs_spread", "vr5"])].copy()
    prim = add_holm(prim)
    h1 = h1.merge(prim[["series", "event", "p_holm"]], on=["series", "event"], how="left")
    results["h1"] = h1

    # H3 主检验
    h3 = add_holm(effects_table({k: D[k] for k in QUANT_SIGNALS}, EVENTS))
    results["h3"] = h3

    # H2 全样本 λ
    allg = lam[lam.group == "all"].pivot(index="date", columns="signal", values="lam")
    allg.index = pd.to_datetime(allg.index)
    results["h2"] = effects_table({k: allg[k] for k in QUANT_SIGNALS + VALUE_SIGNALS}, EVENTS, placebo=False)

    # 第三重差分
    vb = D[VALUE_SIGNALS].mean(1)
    results["ddd"] = add_holm(effects_table({k: D[k] - vb for k in QUANT_SIGNALS}, EVENTS, placebo=False))

    # 稳健性
    rob = []
    t = effects_table({k: D[k] for k in QUANT_SIGNALS}, EVENTS, placebo=False, drop_excluded=False)
    t["spec"] = "no_exclusion"; rob.append(t)
    t = effects_table({k: D[k] for k in QUANT_SIGNALS}, [E1_EFFECTIVE], placebo=False)
    t["spec"] = "E1_effective"; rob.append(t)
    for name in ("turn", "small"):
        Dx = diff_series(pd.read_parquet(CLEAN / f"lam_{name}.parquet"))
        Dx.index = pd.to_datetime(Dx.index)
        t = effects_table({k: Dx[k] for k in QUANT_SIGNALS}, EVENTS, placebo=False)
        t["spec"] = f"exposure_{name}"; rob.append(t)
    t = effects_table({k: D[k] for k in QUANT_SIGNALS}, [E3], placebo=False)
    t["spec"] = "E3_descriptive"; rob.append(t)
    t = effects_table({k: D[k] for k in VALUE_SIGNALS + ["mom_12_1", "beta_250"]}, EVENTS, placebo=False)
    t["spec"] = "placebo_outcomes"; rob.append(t)
    t = effects_table(fd, [E1_EFFECTIVE, E3], placebo=False)
    t["spec"] = "first_stage_extra_events"; rob.append(t)
    results["robust"] = pd.concat(rob, ignore_index=True)

    # 描述：各期均值
    results["means"] = pd.DataFrame({
        "pre_mean_all": allg[(allg.index < "2023-09-01")].mean(),
        "pre_t_all": allg[(allg.index < "2023-09-01")].mean() / (allg[(allg.index < "2023-09-01")].std() / np.sqrt((allg.index < "2023-09-01").sum())),
        "pre_mean_D": D[D.index < "2023-09-01"].mean(),
    })
    for k, v in results.items():
        v.to_csv(OUT / f"{k}.csv", index=(k == "means"), float_format="%.6g")
    log("tests written: " + ", ".join(results))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    stages = {"weekly": stage_weekly, "lam": stage_lam, "first": stage_first, "tests": stage_tests}
    for name, fn in stages.items():
        if a.stage in (name, "all"):
            log(f"stage {name}")
            fn()


if __name__ == "__main__":
    main()
