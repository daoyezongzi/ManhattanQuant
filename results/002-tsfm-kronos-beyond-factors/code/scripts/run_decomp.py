import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import kreval
from kdecomp.analysis import decompose, factor_descriptions
from kdecomp.comparison import build_comparisons
from kdecomp.factors import DAILY_COLUMNS, build_new_factors
from kdecomp.inputs import CHRONOS_COLUMNS, align_chronos, read_chronos
from kmain.data import OOS_START, coverage, merge_signals, read_signals, study_dates
from kmain.evaluation import TARGET, _residual_signal, impute_controls


MODEL_LABELS = {"kronos": "Kronos", "chronos_bolt": "Chronos-Bolt", "chronos_t5": "Chronos-T5"}


def verify_t5(root, oos):
    actual = kreval.ic_series(oos, "base_residual", TARGET)
    reference = pd.read_csv(root / "outputs/main/primary.csv").set_index("metric").loc["H2 residual RankIC"]
    if actual.count() != reference.weeks or not np.isclose(actual.mean(), reference.estimate, atol=1e-12, rtol=0):
        raise ValueError(f"T5 基础集残差 RankIC 复核不通过。复算 {actual.mean():.15f}（{actual.count()} 周），"
                         f"原表 {reference.estimate:.15f}（{reference.weeks} 周）")
    print(f"T5 基础集残差 RankIC {actual.mean():.15f}（{actual.count()} 周）", flush=True)


def publish(tables, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False)


def run(root, model="all"):
    clean = root / "data/clean"
    market = pd.read_parquet(clean / "market_daily_csi800_plutus.parquet")
    dates = study_dates(pd.DatetimeIndex(market.date))
    weekly = pd.read_parquet(clean / "factors_weekly_plutus.parquet")
    weekly = weekly.loc[weekly.index.get_level_values("date").isin(dates)]
    predictions, files = read_signals(root / "outputs/kronos/small", dates)
    eligible = merge_signals(weekly, predictions)
    daily, _ = coverage(eligible, dates, files)
    if not daily.usable.all() or ((dates >= OOS_START).sum(), (dates < OOS_START).sum()) != (109, 75):
        raise ValueError("T6 需要完整的 109 个样本外周和 75 个截止日前周")

    inputs = {"kronos": eligible.kronos_ret5}
    requested = list(MODEL_LABELS) if model == "all" else [model]
    if model != "kronos":
        chronos = align_chronos(read_chronos(root / "outputs/chronos", dates), inputs["kronos"])
        inputs.update({name: chronos[column] for name, column in CHRONOS_COLUMNS.items()})

    oos_mask = eligible.index.get_level_values("date") >= OOS_START
    imputed = {"oos": impute_controls(eligible.loc[oos_mask]), "pre": impute_controls(eligible.loc[~oos_mask])}
    kronos_oos = imputed["oos"].assign(raw=inputs["kronos"])
    kronos_oos["base_residual"] = _residual_signal(kronos_oos, False)
    verify_t5(root, kronos_oos)

    panel = pd.read_parquet(clean / "panel_daily_csi800_plutus.parquet", columns=DAILY_COLUMNS)
    new = build_new_factors(panel, market, dates)
    descriptions = {}
    for period, data in imputed.items():
        descriptions[period] = factor_descriptions(eligible.loc[data.index].join(new, validate="one_to_one"))

    from kdecomp.plotting import plot_results

    output = root / "outputs/decomp"
    tables_by_model, scores_by_model = {}, {}
    for name in requested:
        parts, scores = {}, []
        for period, data in imputed.items():
            print(f"T6 {name} {period} 截面分解", flush=True)
            if name == "kronos" and period == "oos":
                data = kronos_oos
            else:
                data = data.assign(raw=inputs[name])
                data["base_residual"] = _residual_signal(data, False)
            tables, signals = decompose(data.join(new, validate="one_to_one"))
            tables["coverage"], tables["factor_correlations"] = descriptions[period]
            parts[period] = tables
            scores.append(signals)
        tables_by_model[name] = {
            table: pd.concat([values[table].assign(period=period) for period, values in parts.items()],
                             ignore_index=True) for table in parts["oos"]
        }
        scores_by_model[name] = pd.concat(scores).sort_index()

    for name, tables in tables_by_model.items():
        directory = output / name
        publish(tables, directory)
        plot_results(tables, directory, MODEL_LABELS[name])
    if model == "all":
        publish(build_comparisons(tables_by_model, scores_by_model), output / "comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="T6 forecast decomposition")
    parser.add_argument("--model", choices=["all", *MODEL_LABELS], default="all")
    run(ROOT, parser.parse_args().model)
