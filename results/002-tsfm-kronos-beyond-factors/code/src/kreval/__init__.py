from collections.abc import Sequence

import numpy as np
import pandas as pd

from .portfolio import backtest_long_short, quantile_portfolios
from .statistics import (assert_no_lookahead, fama_macbeth, ic_series, min_detectable_ic,
                         newey_west_mean_test, residualize, spanning_alpha)


def summary_report(panel: pd.DataFrame, signal_col: str = "signal", ret_col: str = "fwd_ret",
                   factor_cols: Sequence[str] = (), industry_col: str | None = None,
                   nw_lags: int = 4, periods_per_year: float = 52) -> dict:
    """汇总原始与残差 IC、截面回归、十分组收益差以及扣费后的多空 Sharpe。"""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    raw = ic_series(panel, signal_col, ret_col)
    adjusted = panel.copy()
    adjusted[signal_col] = residualize(panel, signal_col, factor_cols, industry_col)
    residual = ic_series(adjusted, signal_col, ret_col)
    spread = quantile_portfolios(panel, signal_col, ret_col)["long_short"]
    net = backtest_long_short(panel, signal_col, ret_col)["ls_net"]
    volatility = net.std()
    return dict(raw_ic=raw, residual_ic=residual, raw_ic_test=newey_west_mean_test(raw, nw_lags),
                residual_ic_test=newey_west_mean_test(residual, nw_lags),
                fm=fama_macbeth(panel, ret_col, [signal_col, *factor_cols], nw_lags),
                decile_spread=spread, net_ls_sharpe=(net.mean() / volatility * np.sqrt(periods_per_year)
                                                     if volatility > 0 else np.nan))
