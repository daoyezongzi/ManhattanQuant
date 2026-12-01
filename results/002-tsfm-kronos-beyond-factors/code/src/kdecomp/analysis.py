import numpy as np
import pandas as pd

import kreval
from kmain.evaluation import ADJUSTMENTS, CONTROLS, TARGET, _fm

from .factors import NEW_FACTORS


EXTENDED = [*CONTROLS, *NEW_FACTORS]
EXTENDED_ADJUSTMENTS = [*ADJUSTMENTS, *NEW_FACTORS]
NORMALIZATION_FACTORS = ["dev_90", "rev_5", "rev_1m"]


def standardized_design(group):
    names = ["raw", *EXTENDED_ADJUSTMENTS]
    valid = group[names].dropna()
    continuous = [name for name in EXTENDED if name != "ep_neg"]
    factors = valid[EXTENDED_ADJUSTMENTS].copy()
    values = factors[continuous]
    factors[continuous] = values.clip(values.quantile(.01), values.quantile(.99), axis=1)
    factors = (factors - factors.mean()) / factors.std(ddof=0).replace(0, 1)
    raw = valid.raw
    signal = (raw - raw.mean()) / raw.std(ddof=0)
    return factors, signal


def fit_signal(factors, signal):
    design = np.column_stack([np.ones(len(signal)), factors])
    u, singular, vt = np.linalg.svd(design, full_matrices=len(signal) < design.shape[1])
    tolerance = singular[0] * max(design.shape) * np.finfo(float).eps
    rank = int((singular > tolerance).sum())
    coef = vt[:rank].T @ ((u[:, :rank].T @ signal.to_numpy()) / singular[:rank])
    residual = signal - design @ coef
    names = ["const", *factors.columns]
    identified = np.isclose(np.linalg.norm(vt[rank:], axis=0), 0, atol=1e-9)
    return residual, pd.Series(coef, index=names), pd.Series(identified, index=names)


def factor_descriptions(panel):
    counts = panel[NEW_FACTORS].count()
    coverage = pd.DataFrame({"available_rows": counts, "eligible_rows": len(panel),
                             "coverage": counts / len(panel)}).rename_axis("factor").reset_index()
    correlations = []
    for factor in NEW_FACTORS:
        for control in CONTROLS:
            weekly = kreval.ic_series(panel, factor, control)
            correlations.append(dict(factor=factor, base_factor=control,
                                     mean_spearman=weekly.mean(), weeks=weekly.count()))
    return coverage, pd.DataFrame(correlations)


def decompose(data):
    data = data.copy()
    new = data[NEW_FACTORS]
    data[NEW_FACTORS] = new.fillna(new.groupby(level="date").transform("median"))
    weekly_fits, weekly_coefficients, weekly_signals = [], [], []
    for date, group in data.groupby(level="date"):
        factors, signal = standardized_design(group)
        if len(signal) != group.raw.count() or not np.isfinite(signal).all():
            raise ValueError(f"{date.date()} 无法在相同的预测样本上标准化基础集和扩展集")
        decomposition = pd.DataFrame(index=signal.index)
        for model, terms in (("base", ADJUSTMENTS), ("extended", EXTENDED_ADJUSTMENTS)):
            residual, coef, identified = fit_signal(factors[terms], signal)
            r2 = 1 - (residual ** 2).sum() / (signal ** 2).sum()
            weekly_fits.append(dict(date=date, model=model, r2=r2, rows=len(signal)))
            weekly_coefficients.append(coef.where(identified).rename_axis("factor")
                                       .reset_index(name="coefficient").assign(date=date, model=model))
        decomposition["extended_residual"] = residual
        for factor in EXTENDED:
            terms = [factor, f"{factor}_missing"] if factor in ("ep", "bp") else [factor]
            decomposition[f"remove_{factor}"] = fit_signal(factors[terms], signal)[0]
            component = factors[factor] * coef[factor]
            decomposition[f"add_{factor}"] = residual + component if identified[factor] else np.nan
        weekly_signals.append(decomposition)

    signals = pd.concat(weekly_signals).join(data[["raw", "base_residual", TARGET]])
    ic = pd.DataFrame({col: kreval.ic_series(signals, col, TARGET)
                       for col in signals.columns.drop(TARGET)})
    raw_ic = ic.raw.mean()
    removal, add_back = [], []
    for factor in EXTENDED:
        removed = kreval.newey_west_mean_test(ic[f"remove_{factor}"])
        share = removed["mean"] / raw_ic if raw_ic != 0 else np.nan
        removal.append(dict(factor=factor, raw_rankic=raw_ic, residual_share=share,
                            removed_share=1 - share, **removed))
        added = ic[f"add_{factor}"].dropna()
        reference = ic.extended_residual.reindex(added.index)
        add_back.append(dict(factor=factor, full_rankic=reference.mean(),
                             rankic_change=(added - reference).mean(),
                             **kreval.newey_west_mean_test(added)))

    fits = pd.DataFrame(weekly_fits)
    coefficients = pd.concat(weekly_coefficients, ignore_index=True)
    coef_summary = pd.DataFrame([
        dict(model=model, factor=factor, **kreval.newey_west_mean_test(
            part.set_index("date").coefficient), positive_weeks=part.coefficient.gt(0).sum(),
             negative_weeks=part.coefficient.lt(0).sum())
        for (model, factor), part in coefficients.groupby(["model", "factor"], sort=False)
    ])
    normalization = []
    extended_coef = coef_summary.loc[coef_summary.model.eq("extended")].set_index("factor")
    for factor in NORMALIZATION_FACTORS:
        rank = kreval.ic_series(data, "raw", factor)
        normalization.append(dict(factor=factor, standardized_coefficient=extended_coef.loc[factor, "mean"],
                                  mean_spearman=rank.mean(), rank_weeks=rank.count()))

    deciles = kreval.quantile_portfolios(signals, "extended_residual", TARGET)
    fm = _fm(data, TARGET, False, adjustments=EXTENDED_ADJUSTMENTS)
    full = pd.DataFrame([
        dict(metric="raw_rankic", **kreval.newey_west_mean_test(ic.raw)),
        dict(metric="base_residual_rankic", **kreval.newey_west_mean_test(ic.base_residual)),
        dict(metric="extended_residual_rankic", **kreval.newey_west_mean_test(ic.extended_residual)),
        dict(metric="fama_macbeth_signal", **fm.set_index("term").loc["signal"].to_dict()),
        dict(metric="extended_q10_minus_q1", **kreval.newey_west_mean_test(deciles.long_short)),
    ])
    full["n"] = full.n.astype(int)
    tables = {
        "r2": fits.groupby("model", sort=False).r2.agg(mean_r2="mean", weeks="count").reset_index(),
        "coefficients": coef_summary,
        "single_removal": pd.DataFrame(removal),
        "add_back": pd.DataFrame(add_back),
        "full_removal": full,
        "normalization": pd.DataFrame(normalization),
        "weekly_r2": fits,
        "weekly_coefficients": coefficients,
        "weekly_rankic": ic.reset_index(),
        "weekly_deciles": deciles.reset_index(),
        "fama_macbeth": fm,
    }
    return tables, signals[["raw", "extended_residual", TARGET]].join(data[["fwd_ret_5_close"]])
