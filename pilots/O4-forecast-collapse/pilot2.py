"""O4′ 可行性检验第二轮：不同生成方式的模型，预测幅度是否不同（只看预测侧）。

模型（同一批日期、同一批股票）：
  kronos      ：Aletheia 已有的 Kronos-small 预测（10 条采样路径的均值 kronos_ret5；另有中位数）
  chronos_t5  ：amazon/chronos-t5-small，采样式（逐步采样 20 条路径），取样本均值与中位数
  chronos_bolt：amazon/chronos-bolt-small，直接输出分位数，取 0.5 分位，另存 0.1/0.9 分位
统计量只用预测本身与预测时点（含）以前的历史价格；**不计算预测与未来实际收益的任何关联**。

需要环境变量 PLUTUS_ROOT、ALETHEIA_ROOT；在 conda 环境 torch5060 中运行，PYTHONPATH 指向 out/gpu_deps。
输出：out/pilot2_forecasts/<date>.parquet（逐日保存，断点续跑）、out/pilot2_stats.csv、out/pilot2_compare.json
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FC = OUT / "pilot2_forecasts"
FC.mkdir(parents=True, exist_ok=True)
DAILY = Path(os.environ["PLUTUS_ROOT"]) / "finData" / "cn_ashare" / "daily"
KRONOS = Path(os.environ["ALETHEIA_ROOT"]) / "outputs" / "kronos" / "small"
CACHE = OUT / "hf_cache" / "hub"
CTX, MIN_CTX, H, BATCH, T5_SAMPLES, SEED = 64, 61, 5, 64, 20, 42
N_DATES = int(os.environ.get("PILOT2_NDATES", 24))     # 先用 2 个日期试跑，再跑全部 24 个


def load_prices():
    df = pd.concat([pd.read_parquet(DAILY / f"{y}.parquet",
                                    columns=["trade_date", "ticker", "close", "adj_factor", "is_suspended"])
                    for y in range(2022, 2027)], ignore_index=True)
    ok = ~df.is_suspended & (df.close > 0) & (df.adj_factor > 0)
    df = df[ok].copy()
    df["px"] = df.close * df.adj_factor
    df["trade_date"] = pd.to_datetime(df.trade_date)
    return df.pivot(index="trade_date", columns="ticker", values="px").sort_index()


def to_ticker(code):
    ex, sym = code.split(".")
    return f"{sym}.{ex.upper()}"


def main():
    torch.manual_seed(SEED)
    weekly = pd.read_csv(OUT / "kronos_weekly.csv", parse_dates=["date"])
    dates = weekly.date.sort_values().iloc[np.linspace(0, len(weekly) - 1, N_DATES).round().astype(int)].tolist()
    px = load_prices()
    pipes = {
        "chronos_bolt": BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cuda",
                                                            dtype=torch.float32, cache_dir=CACHE),
        "chronos_t5": BaseChronosPipeline.from_pretrained("amazon/chronos-t5-small", device_map="cuda",
                                                          dtype=torch.float32, cache_dir=CACHE),
    }
    for d in dates:
        path = FC / f"{d.date()}.parquet"
        if path.exists():
            continue
        k = pd.read_parquet(KRONOS / f"{d.date()}.parquet")
        k["ticker"] = k.code.map(to_ticker)
        hist = px.loc[:d]
        if hist.index[-1] != d:
            raise SystemExit(f"{d.date()} 不是交易日")
        win = hist.iloc[-260:]
        rows = []
        tick = [t for t in k.ticker if t in win.columns]
        ctx = np.full((len(tick), CTX), np.nan, np.float32)
        keep = []
        for i, t in enumerate(tick):
            s = win[t].dropna()
            if len(s) < MIN_CTX or s.index[-1] != d:
                continue
            v = s.iloc[-CTX:].to_numpy()
            ctx[i, -len(v):] = v / v[-1]
            keep.append(i)
        tick = [tick[i] for i in keep]
        ctx = torch.from_numpy(ctx[keep])
        res = pd.DataFrame({"date": d, "ticker": tick})
        with torch.no_grad():
            q, smp = [], []
            for b in ctx.split(BATCH):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    q.append(pipes["chronos_bolt"].predict_quantiles(b, prediction_length=H,
                                                                     quantile_levels=[0.1, 0.5, 0.9])[0].float())
                smp.append(pipes["chronos_t5"].predict(b, prediction_length=H, num_samples=T5_SAMPLES).float())
            q = torch.cat(q)[:, H - 1, :].cpu().numpy() - 1          # 相对起点的第 5 步收益
            smp = torch.cat(smp)[:, :, H - 1].cpu().numpy() - 1
        res["bolt_q10"], res["bolt_q50"], res["bolt_q90"] = q[:, 0], q[:, 1], q[:, 2]
        res["t5_mean"], res["t5_median"] = smp.mean(1), np.median(smp, 1)
        res["t5_q10"], res["t5_q90"] = np.quantile(smp, 0.1, 1), np.quantile(smp, 0.9, 1)
        res = res.merge(k[["ticker", "kronos_ret5", "kronos_ret5_median", "kronos_ret5_std"]], on="ticker", how="left")
        # 历史量（预测时点及以前）
        h5 = win.iloc[-1] / win.iloc[-6] - 1
        vol = np.log(win).diff().iloc[-60:].std()
        res["hist_ret5"] = res.ticker.map(h5)
        res["vol60"] = res.ticker.map(vol)
        res.to_parquet(path, index=False)
        print(d.date(), len(res), flush=True)

    allf = pd.concat([pd.read_parquet(FC / f"{d.date()}.parquet") for d in dates], ignore_index=True)
    points = {"kronos_mean": "kronos_ret5", "kronos_median": "kronos_ret5_median",
              "t5_mean": "t5_mean", "t5_median": "t5_median", "bolt_median": "bolt_q50"}
    stats = []
    for d, g in allf.groupby("date"):
        g = g.dropna(subset=list(points.values()) + ["hist_ret5", "vol60"])
        hsd = g.hist_ret5.std()
        hiqr = g.hist_ret5.quantile(.75) - g.hist_ret5.quantile(.25)
        for name, col in points.items():
            x = g[col]
            stats.append({"date": d, "model": name, "n": len(g),
                          "sd_ratio": x.std() / hsd,
                          "iqr_ratio": (x.quantile(.75) - x.quantile(.25)) / hiqr,
                          "near_zero_share": float((x.abs() < 0.001).mean()),
                          "corr_abspred_vol60": np.corrcoef(x.abs(), g.vol60)[0, 1]})
        stats.append({"date": d, "model": "bolt_interval", "n": len(g),
                      "interval_over_vol": float(((g.bolt_q90 - g.bolt_q10) / (g.vol60 * np.sqrt(5))).median())})
        stats.append({"date": d, "model": "t5_interval", "n": len(g),
                      "interval_over_vol": float(((g.t5_q90 - g.t5_q10) / (g.vol60 * np.sqrt(5))).median())})
        stats.append({"date": d, "model": "kronos_pathsd", "n": len(g),
                      "interval_over_vol": float((g.kronos_ret5_std / (g.vol60 * np.sqrt(5))).median())})
    st = pd.DataFrame(stats)
    st.to_csv(OUT / "pilot2_stats.csv", index=False)

    rng = np.random.default_rng(SEED)
    piv = st.pivot(index="date", columns="model", values="sd_ratio")

    def boot(series):
        s = series.dropna().to_numpy()
        bs = [np.median(rng.choice(s, len(s))) for _ in range(2000)]
        return {"median": float(np.median(s)), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}

    comp = {"dates": len(dates), "rows": int(len(allf)),
            "sd_ratio_by_model": {m: boot(piv[m]) for m in points},
            "sd_ratio_log_diff_vs_kronos_mean": {m: boot(np.log(piv[m] / piv["kronos_mean"]))
                                                 for m in points if m != "kronos_mean"}}
    sp = []
    for d, g in allf.groupby("date"):
        c = g[list(points.values())].rank().corr()
        sp.append(c.where(np.triu(np.ones(c.shape, bool), 1)).stack())
    comp["spearman_between_models_median"] = pd.concat(sp, axis=1).median(1).round(3).rename_axis(
        ["a", "b"]).reset_index(name="rho").to_dict("records")
    for m in ("near_zero_share", "iqr_ratio", "corr_abspred_vol60"):
        comp[f"{m}_median"] = st.pivot(index="date", columns="model", values=m)[list(points)].median().round(4).to_dict()
    comp["interval_over_vol_median"] = st.pivot(index="date", columns="model", values="interval_over_vol")[
        ["bolt_interval", "t5_interval", "kronos_pathsd"]].median().round(4).to_dict()
    (OUT / "pilot2_compare.json").write_text(json.dumps(comp, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
    print(json.dumps(comp, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
