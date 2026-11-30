"""O2 可行性检验：中证 1000 纳入线。只检验识别要素，不触碰结果变量（异象收益）。

检验内容
  A. 纳入线还原：按编制方案的近似规则，在每次定期调整时给非中证800股票排名，检验排名对实际调入、调出的预测力；
  B. 分配第一阶段：在调入线（新股票排名≤800优先）和调出线（老成分排名≤1200保留）附近，纳入概率是否有跳变；
  C. 交易活动第一阶段：调入线附近，调整后 3 个月相对调整前 3 个月的换手变化是否有跳变（量化资金进入的代理）；
  D. 平衡性：调整前的市值、过去 12 个月收益、换手在调入线两侧是否连续；
  E. 样本量。

近似规则（中证 1000 编制方案的简化版，以下均以审核截止日计）：
  样本空间：上市满一年、非 ST、不属于调整后的中证 800；剔除过去一年日均成交额最低的 20%；
  按过去一年日均总市值降序排名。新股票排名 ≤800 优先调入，老成分排名 ≤1200 优先保留（缓冲区）。
  审核截止日：6 月调整用 4 月 30 日，12 月调整用 10 月 31 日。调整前成分取 5 月（11 月）最后一个交易日，调整后取 6 月（12 月）快照。
需要环境变量 PLUTUS_ROOT。输出写入本目录 out/（不进 git）。
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "variant_listed3m"
OUT.mkdir(exist_ok=True)
PLUTUS = Path(os.environ["PLUTUS_ROOT"]) / "finData"


def membership(index):
    t = PLUTUS / index / "tensor"
    d = pd.to_datetime(np.load(t / "dates.npy", allow_pickle=True))
    s = [x.split(":")[1] for x in np.load(t / "security_ids.npy", allow_pickle=True)]
    m = np.load(t / "membership_mask.npy")
    return pd.DataFrame(m, index=d, columns=s)


def load_daily():
    cols = ["trade_date", "ticker", "total_mv", "amount", "turnover_rate", "is_st", "is_suspended", "close", "adj_factor"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted((PLUTUS / "cn_ashare" / "daily").glob("*.parquet"))])
    df["trade_date"] = pd.to_datetime(df.trade_date)
    return df


def local_linear(x, y, c, h, side_col=None):
    """三角核局部线性断点估计：跳变 = 右侧截距 − 左侧截距（x ≤ c 为处理侧时取负号由调用者处理）。"""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d = d[(d.x - c).abs() <= h]
    if len(d) < 30:
        return dict(jump=np.nan, se=np.nan, p=np.nan, n=len(d))
    d["r"] = d.x - c
    d["t"] = (d.r <= 0).astype(float)          # 排名越小越靠前：r ≤ 0 为"线内"
    d["w"] = 1 - d.r.abs() / h
    X = sm.add_constant(np.column_stack([d.t, d.r, d.t * d.r]))
    fit = sm.WLS(d.y, X, weights=d.w).fit(cov_type="HC1")
    return dict(jump=fit.params.iloc[1], se=fit.bse.iloc[1], p=fit.pvalues.iloc[1], n=len(d))


def main():
    daily = load_daily()
    sec = pd.read_parquet(PLUTUS / "cn_ashare" / "reference" / "securities.parquet").set_index("ticker")
    m300, m500, m1000 = membership("csi300"), membership("csi500"), membership("csi1000")
    days = m1000.index
    mv = daily.pivot(index="trade_date", columns="ticker", values="total_mv")
    amt = daily.pivot(index="trade_date", columns="ticker", values="amount")
    turn = daily.pivot(index="trade_date", columns="ticker", values="turnover_rate").where(
        ~daily.pivot(index="trade_date", columns="ticker", values="is_suspended").fillna(True).astype(bool))
    st = daily.pivot(index="trade_date", columns="ticker", values="is_st").fillna(False).astype(bool)
    px = daily.assign(q=daily.close * daily.adj_factor).pivot(index="trade_date", columns="ticker", values="q")

    reviews = []
    for y in range(2020, 2027):
        for mon, cut in ((6, f"{y}-04-30"), (12, f"{y}-10-31")):
            if pd.Timestamp(f"{y}-{mon:02d}-01") > days[-1]:
                continue
            reviews.append((y, mon, pd.Timestamp(cut)))
    rows, acc = [], []
    for y, mon, cut in reviews:
        pre_day = days[days < pd.Timestamp(f"{y}-{mon:02d}-01")][-1]
        post_day = days[days <= pd.Timestamp(f"{y}-{mon:02d}-01") + pd.offsets.MonthEnd(0)][-1]
        win = mv.loc[cut - pd.DateOffset(years=1) + pd.Timedelta(days=1): cut]
        a = amt.loc[win.index]
        cand = win.columns
        listed = sec.list_date.reindex(cand) <= cut - pd.DateOffset(months=3)
        not_st = ~st.loc[:cut].iloc[-1].reindex(cand).fillna(True)
        in800_post = (m300.loc[post_day].reindex(cand).fillna(False) | m500.loc[post_day].reindex(cand).fillna(False))
        ok = listed & not_st & ~in800_post
        avg_mv, avg_amt = win.mean().reindex(cand)[ok], a.mean().reindex(cand)[ok]
        liq_ok = avg_amt >= avg_amt.quantile(0.2)
        rank = avg_mv[liq_ok].rank(ascending=False, method="first")
        pre_mem = m1000.loc[pre_day].reindex(rank.index).fillna(False)
        post_mem = m1000.loc[post_day].reindex(rank.index).fillna(False)
        # 交易活动：调整前 2–4 月（或 8–10 月）与调整后 3 个月的平均换手
        pre_turn = turn.loc[cut - pd.DateOffset(months=3) + pd.Timedelta(days=1): cut].mean()
        post_start = post_day + pd.Timedelta(days=1)
        post_turn = turn.loc[post_start: post_start + pd.DateOffset(months=3)].mean()
        ret12 = px.loc[:cut].iloc[-1] / px.loc[:cut - pd.DateOffset(years=1)].iloc[-1] - 1
        frame = pd.DataFrame({
            "review": f"{y}-{mon:02d}", "ticker": rank.index, "rank": rank.values,
            "pre_member": pre_mem.values, "post_member": post_mem.values,
            "log_mv": np.log(avg_mv[liq_ok].reindex(rank.index)).values,
            "ret12": ret12.reindex(rank.index).values,
            "pre_turn": np.log(pre_turn.reindex(rank.index)).values,
            "d_log_turn": (np.log(post_turn) - np.log(pre_turn)).reindex(rank.index).values,
        })
        rows.append(frame)
        added = set(m1000.columns[m1000.loc[post_day] & ~m1000.loc[pre_day]])
        removed = set(m1000.columns[~m1000.loc[post_day] & m1000.loc[pre_day]])
        r = frame.set_index("ticker")
        acc.append({"review": f"{y}-{mon:02d}", "added": len(added), "removed": len(removed),
                    "added_found_in_ranking": int(sum(t in r.index for t in added)),
                    "added_pred_rank_le_1000": int(sum((t in r.index) and r.loc[t, "rank"] <= 1000 for t in added)),
                    "nonmember_rank_le_800": int(((r["rank"] <= 800) & ~r.pre_member).sum()),
                    "of_which_added": int(((r["rank"] <= 800) & ~r.pre_member & r.post_member).sum()),
                    "member_rank_gt_1200": int(((r["rank"] > 1200) & r.pre_member).sum()),
                    "of_which_removed": int(((r["rank"] > 1200) & r.pre_member & ~r.post_member).sum())})
    panel = pd.concat(rows, ignore_index=True)
    panel.to_parquet(OUT / "pilot_panel.parquet")
    acc = pd.DataFrame(acc)
    acc.to_csv(OUT / "A_prediction_accuracy.csv", index=False)

    res = {}
    entr = panel[~panel.pre_member]
    exits = panel[panel.pre_member]
    for h in (100, 150, 250):
        res[f"B_entry_jump_h{h}"] = local_linear(entr["rank"], entr.post_member.astype(float), 800, h)
        res[f"B_exit_jump_h{h}"] = local_linear(exits["rank"], exits.post_member.astype(float), 1200, h)
        res[f"C_entry_dlogturn_h{h}"] = local_linear(entr["rank"], entr.d_log_turn, 800, h)
        for v in ("log_mv", "ret12", "pre_turn"):
            res[f"D_balance_{v}_h{h}"] = local_linear(entr["rank"], entr[v], 800, h)
    # 同一回归在"实际调入名单"上的朴素比较（非因果，仅描述）：调入股 vs 线附近未调入股的换手变化
    near = entr[(entr["rank"] - 800).abs() <= 250]
    res["C_desc_added_vs_not"] = {
        "added_mean_dlogturn": float(near[near.post_member].d_log_turn.mean()),
        "not_added_mean_dlogturn": float(near[~near.post_member].d_log_turn.mean()),
        "n_added": int(near.post_member.sum()), "n_not": int((~near.post_member).sum())}
    res["E_sample"] = {"reviews": len(reviews), "entry_obs_within_150": int(((entr["rank"] - 800).abs() <= 150).sum()),
                       "exit_obs_within_150": int(((exits["rank"] - 1200).abs() <= 150).sum())}
    # 分箱：纳入概率与换手变化随排名的变化（用于画图）
    entr = entr.assign(bin=(entr["rank"] // 25) * 25)
    entr.groupby("bin").agg(p_added=("post_member", "mean"), d_log_turn=("d_log_turn", "mean"),
                            n=("ticker", "size")).to_csv(OUT / "bins_entry.csv")
    exits.assign(bin=(exits["rank"] // 25) * 25).groupby("bin").agg(
        p_kept=("post_member", "mean"), n=("ticker", "size")).to_csv(OUT / "bins_exit.csv")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(acc.to_string(index=False))
    for k, v in res.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
