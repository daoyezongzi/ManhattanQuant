import numpy as np
import pandas as pd

import kreval


CONTROLS = ["size", "ep", "ep_neg", "bp", "mom_12_1", "rev_1m",
            "vol_20", "turn_20", "amihud_20", "beta_252"]
ADJUSTMENTS = [*CONTROLS, "ep_missing", "bp_missing"]
TARGET = "fwd_ret_5"


def impute_controls(panel: pd.DataFrame) -> pd.DataFrame:
    """在每个调仓日的入选股票中填补中位数，保留估值原始缺失状态。"""
    result = panel.copy()
    numeric = result[CONTROLS].astype(float).replace([np.inf, -np.inf], np.nan)
    for name in ("ep", "bp"):
        result[f"{name}_missing"] = numeric[name].isna().astype(float)
    result[CONTROLS] = numeric.fillna(numeric.groupby(level="date").transform("median"))
    return result


def _residual_signal(panel, industry):
    valid = panel.dropna(subset=["raw", *ADJUSTMENTS, *(["industry"] if industry else [])])
    design = valid.copy()
    continuous = [col for col in CONTROLS if col != "ep_neg"]
    grouped = design[continuous].groupby(level="date")
    dates = design.index.get_level_values("date")
    lower = grouped.quantile(.01).reindex(dates).set_axis(design.index)
    upper = grouped.quantile(.99).reindex(dates).set_axis(design.index)
    design[continuous] = design[continuous].clip(lower, upper)
    return kreval.residualize(design, "raw", ADJUSTMENTS, "industry" if industry else None,
                              winsorize=False).reindex(panel.index)


def _fm(panel, target, industry, *, adjustments=ADJUSTMENTS):
    # 某天缺失指标可能恒为零或与 ep_neg 相同。只汇总当日可以单独识别的系数。
    group_signal = panel.raw.groupby(level="date")
    signal = (panel.raw - group_signal.transform("mean")) / group_signal.transform("std", ddof=0).replace(0, np.nan)
    terms = ["signal", *adjustments]
    required = [target, *terms, *(["industry"] if industry else [])]
    valid = panel.assign(signal=signal)[required].dropna()
    coefficients = {}
    for date, group in valid.groupby(level="date"):
        x = group[terms]
        if industry:
            dummies = pd.get_dummies(group.industry.astype(object), prefix="industry",
                                     drop_first=True, dtype=float)
            x = x.join(dummies)
        x = x.loc[:, x.nunique() > 1]
        if "signal" not in x:
            continue
        scale = x.abs().max()
        design = np.column_stack([np.ones(len(x)), x / scale])
        u, singular, vt = np.linalg.svd(design, full_matrices=len(x) < design.shape[1])
        tol = singular[0] * max(design.shape) * np.finfo(float).eps
        rank = int((singular > tol).sum())
        if len(x) <= rank:
            continue
        coef = vt[:rank].T @ ((u[:, :rank].T @ group[target].to_numpy()) / singular[:rank])
        coef[~np.isclose(np.linalg.norm(vt[rank:], axis=0), 0, atol=1e-9)] = np.nan
        coef[1:] /= scale.to_numpy()
        coefficients[date] = dict(zip(["const", *x.columns], coef))
    weekly = pd.DataFrame.from_dict(coefficients, orient="index").reindex(columns=["const", *terms])
    return pd.DataFrame([dict(term=col, **kreval.newey_west_mean_test(weekly[col]))
                         for col in weekly])


def _ic_test(name, series):
    series = series.dropna()
    test = kreval.newey_west_mean_test(series)
    n = test["n"]
    std = series.std()
    rhos = [series.autocorr(lag) if len(series) > lag + 1
            and series.iloc[lag:].nunique() > 1 and series.iloc[:-lag].nunique() > 1
            else np.nan for lag in range(1, 5)]
    denominator = 1 + 2 * np.sum(rhos)
    effective = n / denominator if denominator > 0 else np.nan
    mde = kreval.min_detectable_ic(std, 1) / np.sqrt(effective) if effective > 0 else np.nan
    mde_reason = ""
    if not np.isfinite(denominator):
        mde_reason = "one or more of the four lag correlations are undefined"
    elif denominator <= 0:
        mde_reason = "the effective sample size denominator is nonpositive"
    fallback_reason = ""
    if np.isfinite(denominator):
        if denominator <= 0:
            fallback_reason = mde_reason
        elif denominator > n:
            fallback_reason = "the effective sample size denominator exceeds the number of weeks"
    fallback_used = bool(fallback_reason)
    decision = ""
    if name == "residual":
        decision = ("unavailable" if pd.isna(test["t"]) else "strong" if test["t"] > 3
                    else "pass" if test["t"] > 2 else "does not pass")
    return dict(signal=name, **test, ic_std=std, mde_denominator=denominator,
                effective_n=effective, min_detectable_ic=mde,
                mde_fallback_used=fallback_used, mde_fallback_reason=fallback_reason,
                fallback_effective_n=n if fallback_used else np.nan,
                fallback_min_detectable_ic=kreval.min_detectable_ic(std, n) if fallback_used else np.nan,
                **{f"rho{i}": rho for i, rho in enumerate(rhos, 1)}, mde_reason=mde_reason,
                h2=decision)


def _run_backtest(data, target, name, band, ema):
    result = kreval.backtest_long_short(data, name, target, band=band, ema_halflife=ema,
                                        top_frac=.10, cost_buy=.00125, cost_sell=.00175)
    return result.reset_index().assign(signal=name, band=band,
                                       ema_halflife=np.nan if ema is None else ema)


def _book_metrics(weekly):
    rows = []
    for (signal, band, ema), trades in weekly.groupby(["signal", "band", "ema_halflife"],
                                                      dropna=False, sort=False):
        for book in ("long", "ls"):
            net = trades[f"{book}_net"]
            complete = net.notna().all()
            growth = net + 1
            annual = np.nan
            if complete and growth.min() >= 0:
                annual = np.expm1(52 * np.log1p(net).mean()) if growth.min() > 0 else -1.
            std = net.std()
            sharpe = np.sqrt(52) * net.mean() / std if complete and std > 0 else np.nan
            rows.append(dict(signal=signal, band=band, ema_halflife=ema, book=book,
                             n=net.count(), periods=len(net), ann_return=annual, sharpe=sharpe,
                             turnover=trades[f"{book}_turnover"].mean()))
    return pd.DataFrame(rows)


def _execution_data(signals, execution, target):
    dates = signals.index.unique("date")
    frame = execution.loc[execution.index.get_level_values("date").isin(dates),
                          [target, "tradable_buy", "tradable_sell"]]
    if not signals.index.isin(frame.index).all():
        raise ValueError("Execution data do not cover every signal row")
    return frame.join(signals, how="left", validate="one_to_one")


def headline_backtest(signals, execution, target=TARGET, signal="residual"):
    """用指定交易标记复算主组合，使用 10% 分组、零缓冲和当周信号。"""
    data = _execution_data(signals.set_index(["date", "code"])[[signal]], execution, target)
    weekly = _run_backtest(data, target, signal, 0., None)
    return weekly, _book_metrics(weekly)


def _spanning(weekly, factors, varying):
    returns = weekly.set_index("date").ls_net
    models = {"locked": list(factors)}
    if len(varying) < len(factors.columns) and varying:
        models["varying_factors"] = varying
    rows = []
    betas = []
    for model, cols in models.items():
        complete = pd.concat([returns, factors[cols]], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        min_weeks = max(30, 3 * (len(cols) + 1))
        details = dict(model=model, min_weeks=min_weeks, nw_lags=4)
        if len(complete) < min_weeks:
            reason = f"{len(complete)} complete weeks; at least {min_weeks} required"
        elif np.linalg.matrix_rank(np.column_stack([np.ones(len(complete)), complete[cols]])) < len(cols) + 1:
            reason = "factor return design is rank deficient"
        else:
            fit = kreval.spanning_alpha(returns, factors[cols], nw_lags=4)
            betas.extend(dict(model=model, factor=name, beta=value)
                         for name, value in fit.pop("betas").items())
            rows.append(dict(**details, **fit, reason=""))
            continue
        rows.append(dict(**details, alpha=np.nan, se=np.nan, t=np.nan, p=np.nan,
                         n=len(complete), reason=reason))
    return pd.DataFrame(rows), pd.DataFrame(betas, columns=["model", "factor", "beta"])


def evaluate(panel, target=TARGET, industry=False, execution=None):
    """计算一个给定股票池、时间区间和收益口径的全部预注册统计量。"""
    if panel.empty:
        raise ValueError("Evaluation requires a nonempty eligible panel")
    data = impute_controls(panel.sort_index())
    data["raw"] = data.kronos_ret5.replace([np.inf, -np.inf], np.nan)
    data["residual"] = _residual_signal(data, industry)
    signals = data[["raw", "residual"]]
    ic = pd.DataFrame({name: kreval.ic_series(data, name, target)
                       for name in signals}, index=data.index.unique("date"))
    deciles = kreval.quantile_portfolios(data, "residual", target)
    book_data = _execution_data(signals, panel if execution is None else execution, target)
    weekly = pd.concat([_run_backtest(book_data, target, name, band, ema)
                        for name in signals for band in (0., .05, .10) for ema in (None, 2)],
                       ignore_index=True)
    headline = weekly.loc[weekly.signal.eq("residual") & weekly.band.eq(0)
                          & weekly.ema_halflife.isna()]
    factors = pd.DataFrame({factor: kreval.quantile_portfolios(data, factor, target)["long_short"]
                            for factor in CONTROLS})
    varying = data[CONTROLS].groupby(level="date").nunique().max()
    spanning, betas = _spanning(headline, factors, varying.index[varying > 1].tolist())
    return dict(ic_weekly=ic.reset_index(),
                ic_tests=pd.DataFrame([_ic_test(col, ic[col]) for col in ic]),
                fm=_fm(data, target, industry),
                deciles_weekly=deciles.reset_index(),
                decile_means=pd.DataFrame([dict(portfolio=col, **kreval.newey_west_mean_test(deciles[col]))
                                           for col in deciles]),
                backtest_weekly=weekly, backtest=_book_metrics(weekly),
                factor_ls_weekly=factors.reset_index(), spanning=spanning, spanning_betas=betas,
                signals=signals.reset_index())
