from pathlib import Path

import pandas as pd

from kdata.source_plutus import dataset_path, read_official_prices

from .calibration import calibrate
from .data import OOS_START, coverage, merge_signals, read_signals
from .diagnostics import forecast_diagnostics
from .evaluation import evaluate, headline_backtest
from .robustness import holm_adjust, official_tradability, pre_post_difference, tradability_changes


def window(frame, dates):
    return frame.loc[frame.index.get_level_values("date").isin(dates)]


def analyze(weekly, merged, daily, monthly, root: Path):
    results = {
        "coverage_weekly": daily.reset_index(),
        "coverage_monthly": monthly.reset_index(),
    }
    usable = daily.index[daily.usable]
    post = usable[usable >= OOS_START]
    pre = usable[usable < OOS_START]
    specs = {}
    status = []

    def run(name, panel, dates, expected, target="fwd_ret_5", industry=False):
        sample = window(panel, dates)
        valid_dates = sample["kronos_ret5"].dropna().index.unique("date")
        status.append(dict(spec=name, expected_dates=len(expected), available_dates=len(valid_dates),
                           signal_rows=sample.kronos_ret5.count(), target=target))
        if len(valid_dates):
            specs[name] = evaluate(window(sample, valid_dates), target=target, industry=industry,
                                   execution=window(weekly, valid_dates))

    expected_post = daily.index[daily.index >= OOS_START]
    expected_pre = daily.index[daily.index < OOS_START]
    run("oos", merged, post, expected_post)
    run("pre", merged, pre, expected_pre)
    run("close", merged, post, expected_post, target="fwd_ret_5_close")
    run("industry", merged, post, expected_post, industry=True)
    run("csi300", merged.loc[merged.in_csi300], post, expected_post)
    directory = root / "outputs" / "kronos"
    base, files = read_signals(directory / "base", expected_post)
    base_panel = merge_signals(window(weekly, expected_post), base)
    base_daily, _ = coverage(base_panel, expected_post, files)
    run("base", base_panel, base_daily.index[base_daily.usable], expected_post)
    results["spec_coverage"] = pd.DataFrame(status)

    for key in ("ic_weekly", "ic_tests", "fm", "deciles_weekly", "decile_means",
                "backtest_weekly", "backtest", "factor_ls_weekly", "spanning", "spanning_betas"):
        frames = [part[key].assign(spec=name) for name, part in specs.items() if not part[key].empty]
        if frames:
            results[key] = pd.concat(frames, ignore_index=True)
        else:
            results[key] = next(iter(specs.values()))[key].iloc[:0].assign(spec="")

    comparisons = []
    if "pre" in specs and "oos" in specs:
        before = specs["pre"]["ic_weekly"].set_index("date")
        after = specs["oos"]["ic_weekly"].set_index("date")
        for signal in ("raw", "residual"):
            comparisons.append(dict(signal=signal, **pre_post_difference(before[signal], after[signal])))
    results["pre_post"] = pd.DataFrame(comparisons, columns=[
        "signal", "pre_mean", "post_mean", "difference", "se", "t", "p", "n_pre", "n_post"])
    tests = results["ic_tests"]
    family = tests.loc[tests.spec.ne("oos"), ["spec", "signal", "p"]].copy()
    if comparisons:
        family = pd.concat([family, results["pre_post"][["signal", "p"]].assign(spec="pre_minus_post")],
                           ignore_index=True)
    family["p_holm"] = holm_adjust(family["p"])
    results["robustness_holm"] = family
    for key, term in (("fm", "term"), ("decile_means", "portfolio"), ("spanning", "model")):
        frame = results[key]
        secondary = frame.loc[frame.spec.ne("oos")]
        frame["p_holm"] = secondary.groupby(term)["p"].transform(holm_adjust)

    dates = weekly.index.get_level_values("date")
    bars = pd.read_parquet(root / "data/clean/panel_daily_csi800_plutus.parquet",
                           columns=["date", "code", "open", "qfq_open", "qfq_close", "preclose", "suspended", "outDate"])
    official_prices = read_official_prices(dataset_path(), dates.min(), bars.date.max(),
                                           weekly.index.get_level_values("code").unique())
    official = official_tradability(weekly.index, bars, official_prices)
    masks = {"study": pd.Series(True, index=weekly.index),
             "oos": pd.Series(dates >= OOS_START, index=weekly.index),
             "oos_with_signal": merged.kronos_ret5.notna().reindex(weekly.index, fill_value=False)
                                & (dates >= OOS_START)}
    results["official_limit_changes"] = tradability_changes(weekly, official, masks).reset_index(drop=True)
    original = weekly[official.columns]
    changed = weekly.eligible & original.ne(official).any(axis=1)
    results["official_changed_rows"] = original.loc[changed].add_prefix("T1_").join(
        official.loc[changed].add_prefix("official_")).reset_index()
    result_name = "oos" if "oos" in specs else "pre"
    execution = window(weekly, post if result_name == "oos" else pre).copy()
    execution[official.columns] = official.reindex(execution.index)
    reference = specs[result_name]
    headline = reference["backtest"]
    baseline = headline.loc[headline.band.eq(0) & headline.ema_halflife.isna()]
    summaries = [baseline.assign(limits="T1")]
    weekly_books = []
    for signal in ("raw", "residual"):
        trades, summary = headline_backtest(reference["signals"], execution, signal=signal)
        weekly_books.append(trades)
        summaries.append(summary.assign(limits="official"))
    results["official_backtest"] = pd.concat(summaries, ignore_index=True).assign(spec=result_name)
    results["official_backtest_weekly"] = pd.concat(weekly_books, ignore_index=True).assign(spec=result_name)
    results.update(calibrate(window(merged, post), directory / "small"))
    results.update(forecast_diagnostics(window(merged, usable), bars, official_prices))
    return results, result_name
