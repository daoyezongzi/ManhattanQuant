from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .calibration import calibration_description


def _primary(tables, spec):
    ic = tables["ic_tests"].query("spec == @spec").set_index("signal")
    fm = tables["fm"].query("spec == @spec and term == 'signal'").iloc[0]
    spread = tables["decile_means"].query("spec == @spec and portfolio == 'long_short'").iloc[0]
    alpha = tables["spanning"].query("spec == @spec and model == 'locked'").iloc[0]
    rows = []
    for name, row, estimate in (
            ("H2 residual RankIC", ic.loc["residual"], "mean"), ("Raw RankIC", ic.loc["raw"], "mean"),
            ("Fama-MacBeth signal", fm, "mean"), ("Residual Q10 minus Q1", spread, "mean"),
            ("Residual net LS spanning alpha", alpha, "alpha")):
        rows.append(dict(metric=name, estimate=row[estimate], se=row.se, t=row.t, p=row.p,
                         weeks=row.n))
    return pd.DataFrame(rows)


def _figures(tables, spec, directory, tag):
    def save(fig, ax, filename, title, ylabel):
        ax.set_title(f"{tag} | {title}", loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.2)
        if filename.startswith("cumulative"):
            fig.autofmt_xdate(rotation=20)
        fig.tight_layout()
        fig.savefig(directory / f"{filename}.png", dpi=150)
        plt.close(fig)

    ic = tables["ic_weekly"].query("spec == @spec").set_index("date")
    fig, ax = plt.subplots(figsize=(8, 4))
    ic[["raw", "residual"]].cumsum().plot(ax=ax, marker=".", linewidth=1.5)
    save(fig, ax, "cumulative_ic", "Cumulative weekly RankIC", "Sum of weekly RankIC")

    deciles = tables["decile_means"].query("spec == @spec").set_index("portfolio")
    fig, ax = plt.subplots(figsize=(8, 4))
    buckets = [f"q{i}" for i in range(1, 11)]
    ax.bar(buckets, deciles.loc[buckets, "mean"], color="#226e78")
    ax.axhline(0, color="black", linewidth=.7)
    ax.set_xlabel("Residual signal decile (low to high)")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, "decile_bars", "Mean five-session return", "Equal-weight return")

    hist = tables["backtest_weekly"]
    hist = hist.loc[hist.spec.eq(spec) & hist.band.eq(0) & hist.ema_halflife.isna()]
    net = hist.pivot(index="date", columns="signal", values="ls_net")
    fig, ax = plt.subplots(figsize=(8, 4))
    ((1 + net).cumprod(skipna=False) - 1).plot(ax=ax, marker=".", linewidth=1.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, "cumulative_net_ls", "Cumulative net long-short return (no band or EMA)", "Net return")

    pit = tables["h5_pit"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(pit["rank"], pit["share"], color="#226e78")
    if len(pit):
        ax.axhline(1 / len(pit), color="#ac493c", linestyle="--", label="Uniform")
        ax.legend()
        ax.set_xticks(pit["rank"])
    ax.set_xlabel("Rank of realized return")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, "h5_pit", "OOS predictive ranks", "Share of scored stock-weeks")


def _table(frame):
    return frame.astype(object).where(frame.notna(), None).to_markdown(index=False, floatfmt=".6g", missingval="—")


def _report(tables, spec, root, smoke, prefix):
    tag = "SMOKE · " if smoke else ""
    reference = "样本外" if spec == "oos" else "截止日前"
    ic = tables["ic_tests"].query("spec == @spec").set_index("signal")
    residual = ic.loc["residual"]
    decisions = {"strong": "达到强证据阈值（t > 3）", "pass": "通过（t > 2）",
                 "does not pass": "未通过（t ≤ 2）", "unavailable": "无法估计"}
    decision = ("当前结果仅供检查分析流程。缺少调仓日时，换手、EMA、复利和 NW 滞后按现有日期的先后顺序计算。" if smoke
                else f"H2 {decisions[residual.h2]}。")
    status = tables["spec_coverage"].set_index("spec")
    def link(name, label):
        return f"[{label}]({prefix}{name}.csv)"
    def image(name, label):
        return f"![{tag}{label}]({prefix}{name}.png)"
    limits = tables["official_limit_changes"].set_index("scope")
    h5 = tables["h5_summary"].iloc[0]
    robust = tables["ic_tests"].loc[lambda x: x.spec.ne("oos"),
                                    ["spec", "signal", "mean", "t", "n"]]
    holm = tables["robustness_holm"]
    robust = robust.merge(holm, on=["spec", "signal"], how="left")
    diff = tables["pre_post"].merge(holm.loc[holm.spec.eq("pre_minus_post"), ["signal", "p_holm"]],
                                    on="signal", how="left")
    delta_text = _table(diff) if len(diff) else "两个窗口尚未同时取得可用的推理结果。"
    bt = tables["backtest"].query("spec == @spec")
    bt = bt.loc[bt.band.eq(0) & bt.ema_halflife.isna(),
                ["signal", "book", "n", "ann_return", "sharpe", "turnover"]]
    span = tables["spanning"].query("spec == @spec and model == 'locked'").iloc[0]
    span_note = f"十因子 spanning 回归至少需要 {int(span.min_weeks)} 个共同有效周。"
    if pd.isna(span.alpha):
        span_note += (f"当前有 {int(span.n)} 周，未估计 alpha。" if span.n < span.min_weeks
                      else f"本次无法估计，原因是 {span.reason}。")
    power = ic.reset_index()[["signal", "n", "mde_denominator", "effective_n", "min_detectable_ic",
                              "mde_fallback_used", "fallback_effective_n", "fallback_min_detectable_ic"]]
    distribution = tables["forecast_distribution"]
    diagnostics = tables["forecast_diagnostic_summary"]
    official = tables["official_backtest"][["limits", "signal", "book", "n", "ann_return", "sharpe", "turnover"]]
    monthly = tables["coverage_monthly"]
    a = status.loc[spec]
    rank_count = h5.sample_count
    width = f"{int(rank_count)}" if pd.notna(rank_count) else "未知"
    deviations = root / "outputs/kronos/DEVIATIONS.md"
    deviation_text = ""
    if deviations.is_file():
        # 运行方记录的环境及采样变化随本次报告发布，避免将旧测试配置写成正式配置。
        deviation_text = deviations.read_text(encoding="utf-8").partition("\n")[2].strip()
    report = f"""# {tag}T5 Kronos 预注册评估

## {tag}{reference}结果

{_table(tables["primary"])}

{decision} 中证 800 的{reference}窗口有 {int(a.expected_dates)} 个调仓日，本表使用其中 {int(a.available_dates)} 个日期的 {int(a.signal_rows):,} 条有效信号。RankIC 无量纲，Fama–MacBeth 系数表示信号增加一个截面标准差对应的五日收益变化。表中 p 值均为 NW(4) 双侧检验。H2 按正向 t 值判断。{span_note}

{_table(power)}

最小可检测 IC 使用双侧 5% 显著性水平和 80% 检验功效。主列按 n / (1 + 2Σρₖ) 计算有效周数，取前四阶自相关。分母非正或超过实际周数 n 时，最后两列另报按 n 个独立周计算的结果，并标记 mde_fallback_used。无法估计全部四阶相关时，相应数值留空。{link("ic_tests", "逐规格 IC、标准差和自相关")}

{_table(bt)}

上表为无缓冲、无 EMA 的组合。年化净收益按 52 周复利，Sharpe 按零无风险利率及 52 周计算，turnover 为周均买入与卖出权重之和。完整回测另外包含 5%、10% 缓冲及半衰期为两周的 EMA。费用按买入 0.125%、卖出 0.175% 计。{link("backtest", "全部组合")} · {link("backtest_weekly", "逐周交易与费用")} · {link("fm", "截面回归")} · {link("decile_means", "十分组收益")} · {link("spanning", "spanning 回归")}

{image("cumulative_ic", "累计 RankIC")}

{image("decile_bars", "十分组平均收益")}

{image("cumulative_net_ls", "累计多空净收益")}

## {tag}稳健性检验（非确认性）

{_table(robust)}

{delta_text}

差值为截止日前减去样本外期间的 IC 均值。按时间顺序合并两段序列，在含截距和前期指示变量的回归中估计 NW(4) 标准误。Holm 同时校正各稳健性规格的原始、残差 IC 和两项前后差异。其他回归系数、分位组和 spanning 结果分别按同一指标跨规格校正。close 使用五日收盘收益，industry 增加行业哑变量，csi300 按当期沪深 300 成分筛选，base 仅使用正式模型目录中可用的日期。{link("robustness_holm", "校正检验")} · {link("spec_coverage", "各规格的实际与预期日期数")}

{_table(status.reset_index())}

官方限价按下一交易日不复权开盘价计算，比较上限和下限，并保留 T2 的停牌及价格可用性条件。研究期有 {int(limits.loc["study", "changed_rows"]):,} / {int(limits.loc["study", "eligible_rows"]):,} 个合资格股票周的买入或卖出标记变化（{limits.loc["study", "changed_share"]:.6%}），样本外为 {int(limits.loc["oos", "changed_rows"]):,} / {int(limits.loc["oos", "eligible_rows"]):,}（{limits.loc["oos", "changed_share"]:.6%}）。下表在相同日期分别复算原始信号和残差信号的组合。{link("official_limit_changes", "买卖标记变化及分母")}

{_table(official)}

{link("official_changed_rows", "发生变化的调仓日、股票和买卖标记")}

## {tag}预测收益与历史价格的关系（描述性）

{_table(distribution[["scope", "series", "n", "q00", "q01", "q05", "q50", "q95", "q99", "q100", "mean_cs_std"]])}

study 为整个研究窗口，oos 为样本外窗口。两行收益使用同一组合资格且有预测和实际收盘收益的股票周。分位数按股票周合并计算，mean_cs_std 是各调仓日截面样本标准差的等权平均。{link("forecast_distribution", "全部收益分位数")} · {link("forecast_diagnostic_dates", "逐日标准差、相关系数及样本数")}

{_table(diagnostics[["scope", "pairs", "abs_gt_25_share", "valid_bound_pairs", "unscored_bound_pairs", "below_lower", "above_upper", "outside_bound_share"]])}

abs_gt_25_share 的分母是全部配对股票周。outside_bound_share 的分母是限价边界可计算的股票周，分别计数低于五日下限与高于五日上限的预测。边界按随后五个交易日的 Plutus 官方限价与同日行情参考前收之比逐日复合，全天停牌日价格倍率为 1。该项是事后价格范围核对。实际限价按分取整，沿假设价格路径逐日取整可能产生微小差异。

{_table(diagnostics[["scope", "dates", "rho_rev_1m", "rho_mom_12_1", "rho_vol_20", "rho_close_to_mean90"]])}

各项先在当日有有效配对的股票间计算 Spearman 相关，再对有定义的日期等权平均。最后一项为当日前复权收盘价除以含当日在内的 90 日平均前复权收盘价再减 1。该项负相关表示相对历史均价越高的股票，模型通常给出越低的五日收益预测。{link("forecast_diagnostic_summary", "统计分母及各项相关的有效日期数")}

在先导分析的 16 个日期中，12,636 条原始预测有 224 条的绝对收益超过 25%（1.77%）。2024-11-08，sz.000066 收于 22.36 元，90 日均价为 9.57 元，第五日预测收盘均值为 9.84 元。对应预测收益为 −55.98%，实际五日收盘收益为 −12.39%。项目方已在三个案例上与上游 KronosPredictor.predict 核对采样结果。

## {tag}H5 样本外概率校准

{_table(tables["h5_summary"][["sample_count", "n_scored", "chi2", "chi2_df", "chi2_p", "coverage_80", "n_crps_pairs", "crps_kronos", "crps_gaussian"]])}

{calibration_description(h5, tables["h5_pit"])}

先导分析的 12 个样本外日期共有 9,463 个股票周。80% 区间覆盖率为 35.04%，PIT 直方图呈 U 形，两端合计占 51.75%。Kronos 与高斯基准的 CRPS 分别为 0.04694 和 0.02847。先导日期也包含在正式样本中。

以预测第 5 日前复权收盘价相对信号日收盘价的收益计算名次，{width} 条路径对应从 0 到 {width} 的名次。并列时用股票和日期固定种子的均匀随机数确定名次。中央区间采用经验 10% 和 90% 线性分位数，含端点。CRPS 以收益为单位，在相同股票周上比较经验分布与均值为零、标准差为 vol_20 × √5 的 Gaussian 分布。χ² 检验使用名义 p 值，未调整同周股票间与跨周相关性。{link("h5_summary", "计数和缺失明细")}

{image("h5_pit", "H5 名次分布")}

## {tag}执行口径、规格变动与限制

- 覆盖率分母包括研究期内所有合资格股票周，包括推理尚未提供的日期。现有信号 {int(monthly.signal_rows.sum()):,} / {int(monthly.eligible_rows.sum()):,}。T3 要求最近 90 行均有交易，信号可用股票可能与其余合资格股票不同。{link("coverage_monthly", "逐月覆盖率")} · {link("coverage_weekly", "逐周覆盖率")}
- 以当期合资格股票截面中位数填补各控制变量，保留 ep、bp 的缺失指标。整期无观测的控制无法填补。残差回归含截距，连续控制按 1%/99% 分位缩尾并标准化。Fama–MacBeth 使用标准化原始信号和原尺度控制；当日恒定或与其他变量共线的控制系数无法单独识别。主规格使用十个锁定控制，不含行业。分位组并列按代码顺序分配，即使某项控制恒定也会产生按代码分组的收益差。{link("factor_ls_weekly", "各控制的多空收益")}
- 主组合使用 t+1 至 t+6 的开盘收益。节假日前后两个调仓日的间隔可能超过或少于五个交易日，五日收益序列的复利和风险指标按预注册周期计算。收盘目标复算仍沿用下一交易日的开盘交易约束。收益缺失的持仓会使当期组合收益缺失；窗口有缺失时不计算整段年化净收益和 Sharpe。
- 回测按上次执行后的权重计算换手，忽略持有期间权重漂移。初次建仓计费，最后一期没有强制平仓。多空两侧各以一单位资金为目标。未计冲击成本、融资融券费用、券源约束和部分成交。
- 股票池使用历史成分及退市股票，覆盖中证 800 历史并集中的 26 只退市证券。历史成分来自月度快照，公告日期缺失；2026 年 8 月初沿用 7 月末快照。退出前退市的持仓按最后可用复权收盘价计算。行业为晚于部分观测的 BaoStock 快照，历史行业控制存在前视风险。days_listed 使用自然日。Kronos 预训练截止日仅推定为 2024 年 6 月，两个窗口的差异不能单独确定训练数据的影响。

{deviation_text}

运行命令为 `python scripts/run_main.py{" --allow-partial" if smoke else ""}`。正式窗口为 2024-07-05 至 2026-08-07，截止日前窗口为 2023-01-06 至 2024-06-28。
"""
    # 缺失统计量使用同一显示格式，CSV 保留数值空值。
    return report.replace(" nan ", " — ").replace(" nan，", " —，").replace(" nan。", " —。")


def publish(tables, spec, root: Path, smoke: bool, *, output_dir: Path | None = None):
    directory = output_dir if output_dir is not None else root / "outputs" / ("main_smoke" if smoke else "main")
    directory.mkdir(parents=True, exist_ok=True)
    tag = "SMOKE" if smoke else "T5"
    tables["primary"] = _primary(tables, spec)
    _figures(tables, spec, directory, f"{tag} / {spec}")
    for name, frame in tables.items():
        if name == "ic_tests":
            frame = frame.copy()
            frame.loc[frame.spec.ne("oos") | smoke, "h2"] = ""
        frame.assign(run=tag).to_csv(directory / f"{name}.csv", index=False, encoding="utf-8")
    report = directory / "SMOKE.md" if smoke else (directory if output_dir is not None else root) / "REPORT_T5.md"
    prefix = "" if report.parent == directory else "outputs/main/"
    report.write_text(_report(tables, spec, root, smoke, prefix), encoding="utf-8")
    print(f"{tag} | {directory} | {report}", flush=True)
