from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm


def _dates(panel: pd.DataFrame):
    if panel.index.names != ["date", "code"] or not panel.index.is_unique or panel.index.to_frame().isna().any().any():
        raise ValueError("Expected unique, nonmissing (date, code) keys")
    return panel.sort_index().groupby(level="date", sort=False)


def ic_series(panel: pd.DataFrame, signal_col: str, ret_col: str,
              method: Literal["spearman", "pearson"] = "spearman") -> pd.Series:
    """计算每期至少有 30 对有效观测的截面相关系数。"""
    if method not in ("spearman", "pearson"):
        raise ValueError("Expected spearman or pearson")
    values = {}
    for date, group in _dates(panel[[signal_col, ret_col]]):
        pairs = group.replace([np.inf, -np.inf], np.nan).dropna()
        if len(pairs) >= 30:
            values[date] = (pairs.iloc[:, 0].corr(pairs.iloc[:, 1], method=method)
                            if pairs.nunique().min() > 1 else np.nan)
    return pd.Series(values, dtype=float, name="ic").rename_axis("date")


def residualize(panel: pd.DataFrame, signal_col: str, factor_cols: Sequence[str],
                industry_col: str | None = None, winsorize: bool = True,
                zscore: bool = True) -> pd.Series:
    """按日期拟合含截距的 OLS，返回与输入索引一致的残差。"""
    factors = list(factor_cols)
    cols = [signal_col, *factors]
    result = pd.Series(np.nan, index=panel.index, name="residual")
    for _, group in _dates(panel):
        valid = group[cols].replace([np.inf, -np.inf], np.nan).dropna()
        if industry_col is not None:
            valid = valid.loc[group[industry_col].notna()]
        if valid.empty:
            continue
        x = valid[factors]
        if factors and winsorize:
            x = x.clip(x.quantile(.01), x.quantile(.99), axis=1)
        if factors and zscore:
            x = (x - x.mean()) / x.std(ddof=0).replace(0, 1)
        if industry_col is not None:
            industries = group.loc[valid.index, industry_col].astype(object)
            x = x.join(pd.get_dummies(industries, drop_first=True, dtype=float, prefix="industry"))
        design = np.column_stack([np.ones(len(x)), x])
        y = valid[signal_col].to_numpy(dtype=float)
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        result.loc[valid.index] = y - design @ coef
    return result


def _hac(y: pd.Series, design: np.ndarray, lags: int):
    if lags < 0:
        raise ValueError("lags must be nonnegative")
    return sm.OLS(y.to_numpy(dtype=float), design).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def newey_west_mean_test(series: pd.Series, lags: int = 4) -> dict:
    """按时间顺序估计均值、Newey–West 标准误及双侧正态检验。"""
    y = series.replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    if len(y) < 2:
        return dict(mean=y.mean(), se=np.nan, t=np.nan, p=np.nan, n=len(y))
    fit = _hac(y, np.ones((len(y), 1)), lags)
    return dict(mean=fit.params[0], se=fit.bse[0], t=fit.tvalues[0], p=fit.pvalues[0], n=len(y))


def fama_macbeth(panel: pd.DataFrame, ret_col: str, x_cols: Sequence[str],
                 nw_lags: int = 4) -> pd.DataFrame:
    """汇总可识别的逐期截面回归系数，并对各系数均值进行 HAC 检验。"""
    names = ["const", *x_cols]
    coefs = {}
    for date, group in _dates(panel[[ret_col, *x_cols]]):
        valid = group.replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < len(names):
            continue
        design = np.column_stack([np.ones(len(valid)), valid[list(x_cols)]])
        coef, _, rank, _ = np.linalg.lstsq(design, valid[ret_col], rcond=None)
        if rank == len(names):
            coefs[date] = coef
    estimates = pd.DataFrame.from_dict(coefs, orient="index", columns=names)
    return pd.DataFrame([newey_west_mean_test(estimates[name], nw_lags) for name in names], index=names)


def spanning_alpha(strategy_ret: pd.Series, factor_rets: pd.DataFrame, nw_lags: int = 4) -> dict:
    """按共同日期拟合策略收益对因子收益的回归，返回截距、HAC 检验和因子系数。"""
    data = pd.concat([strategy_ret, factor_rets], axis=1, join="inner").sort_index()
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    design = np.column_stack([np.ones(len(data)), data.iloc[:, 1:]])
    if len(data) <= design.shape[1] or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Spanning regression needs a full-rank design and residual degrees of freedom")
    fit = _hac(data.iloc[:, 0], design, nw_lags)
    return dict(alpha=fit.params[0], t=fit.tvalues[0], se=fit.bse[0], p=fit.pvalues[0],
                betas=pd.Series(fit.params[1:], index=factor_rets.columns), n=len(data))


def min_detectable_ic(ic_std: float, n_periods: int, alpha: float = .05, power: float = .8) -> float:
    """使用独立期数与双侧正态近似计算最小可检测 IC。"""
    if ic_std < 0 or n_periods < 1 or not 0 < alpha < 1 or not .5 <= power < 1:
        raise ValueError("Invalid dispersion, period count, significance level or power")
    return float(ic_std * (norm.isf(alpha / 2) + norm.ppf(power)) / np.sqrt(n_periods))


def assert_no_lookahead(panel: pd.DataFrame) -> None:
    """检查是否有特征逐行复制 fwd_ret，包括相同位置的缺失值。"""
    target = panel["fwd_ret"]
    for col in panel.columns.drop("fwd_ret"):
        feature = panel[col]
        if feature.isna().equals(target.isna()) and feature.eq(target).fillna(False)[target.notna()].all() and target.notna().any():
            raise AssertionError(f"{col} is identical to fwd_ret")
