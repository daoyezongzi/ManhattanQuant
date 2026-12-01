import numpy as np
import pandas as pd

from kdecomp.analysis import fit_signal


def test_single_factor_removal_recovers_planted_component():
    index = pd.MultiIndex.from_product([[pd.Timestamp("2024-07-05")], range(40)], names=["date", "code"])
    factor = pd.Series(np.linspace(-2, 2, len(index)), index=index, name="rev_5")
    leftover = factor.pow(2) - factor.pow(2).mean()
    signal = 1.5 - 2.25 * factor + leftover

    residual, coefficients, identified = fit_signal(factor.to_frame(), signal)

    assert identified.all()
    np.testing.assert_allclose(coefficients, [1.5, -2.25], atol=1e-12)
    pd.testing.assert_series_equal(residual, leftover, check_names=False, atol=1e-12)
