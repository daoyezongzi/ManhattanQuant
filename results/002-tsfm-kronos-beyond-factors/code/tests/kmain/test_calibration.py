from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chisquare, norm

from kmain.calibration import calibrate, calibration_description, pit_ranks


@pytest.fixture
def sample_dir(pytestconfig):
    with TemporaryDirectory(dir=pytestconfig.cache.mkdir("kmain_samples")) as directory:
        yield Path(directory)


def test_pit_extremes_middle_and_reproducible_ties():
    keys = pd.MultiIndex.from_product([[pd.Timestamp("2024-07-05")], list("abcd")])
    draws = np.tile([0.0, 1.0, 1.0, 2.0], (4, 1))
    realized = np.array([-1, 3, 1.5, 1])
    ranks = pit_ranks(draws, realized, keys)
    np.testing.assert_array_equal(ranks[:3], [0, 4, 3])
    assert 1 <= ranks[3] <= 3
    np.testing.assert_array_equal(pit_ranks(draws[::-1], realized[::-1], keys[::-1]), ranks[::-1])


@pytest.mark.parametrize("width", [10, 20])
def test_close_distribution_scores_and_matched_gaussian(sample_dir, width):
    day = pd.Timestamp("2024-07-05")
    codes = list("abcdefghi")
    draws = np.arange(width) / 16.0
    realized = np.array([-1, width + 1, 4.5, 4.5, 0, 0, np.nan, 0, 0]) / 16.0
    panel = pd.DataFrame({"date": day, "code": codes, "eligible": True,
                          "kronos_ret5": draws.mean(), "qfq_close_t": 16.0,
                          "fwd_ret_5_close": realized, "vol_20": .025})
    panel.loc[1, "vol_20"] = 0
    panel.loc[3, "vol_20"] = np.nan
    panel.loc[7, "eligible"] = False
    panel.loc[8, "kronos_ret5"] = np.nan
    panel = pd.concat([panel, panel.assign(date=pd.Timestamp("2024-06-28")),
                       panel.assign(date=pd.Timestamp("2026-08-14"))]).set_index(["date", "code"])
    paths = pd.MultiIndex.from_product([codes, range(width)], names=["code", "sample_id"]).to_frame(index=False)
    paths["date"] = day
    paths["pred_close_h5"] = 16.0 + paths["sample_id"]
    paths = paths.loc[paths.code.ne("e") & ~(paths.code.eq("f") & paths.sample_id.eq(4))]
    paths.sample(frac=1, random_state=42).to_parquet(sample_dir / "2024-07-05.samples.parquet", index=False)
    result = calibrate(panel, sample_dir)
    row = result["h5_summary"].iloc[0]
    histogram = result["h5_pit"]
    expected = np.bincount([0, width, 5, 5], minlength=width + 1)
    np.testing.assert_array_equal(histogram["count"], expected)
    assert row.n_eligible_with_signal == 7
    assert row.n_missing_paths == row.n_incomplete_paths == row.n_missing_target_or_anchor == 1
    assert row.n_scored == 4 and row.n_crps_pairs == 3
    assert row.coverage_80 == .5
    assert row.chi2_df == width
    statistic, p_value = chisquare(expected)
    np.testing.assert_allclose([row.chi2, row.chi2_p], [statistic, p_value])

    spread = np.abs(draws[:, None] - draws).mean() / 2
    empirical = [np.abs(draws - value).mean() - spread for value in realized[:3]]
    sigma = .025 * np.sqrt(5)
    z = realized[[0, 2]] / sigma
    gaussian = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    assert row.crps_kronos == pytest.approx(np.mean(empirical))
    assert row.crps_gaussian == pytest.approx((gaussian.sum() + abs(realized[1])) / 3)


@pytest.mark.parametrize("width,coverage,scores,expected_winner", [
    (10, .32, (.04, .03), "高斯基准"), (20, .85, (.005, .009), "Kronos"),
])
def test_calibration_description_tracks_observations(width, coverage, scores, expected_winner):
    counts = np.zeros(width + 1)
    counts[[0, 1, width // 2, width]] = [25, 15, 10, 50]
    pit = pd.DataFrame({"rank": np.arange(width + 1), "share": counts / counts.sum()})
    summary = pd.Series({"n_scored": 100, "sample_count": width, "coverage_80": coverage,
                         "n_crps_pairs": 95, "crps_kronos": scores[0], "crps_gaussian": scores[1]})
    description = calibration_description(summary, pit.iloc[::-1])
    assert f"{coverage:.2%}" in description
    assert f"{(coverage - .8)*100:+.2f} 个百分点" in description
    assert "25.00% 和 50.00%" in description
    assert f"秩 {width // 2} 占 10.00%" in description
    assert f"离散均匀分布下各占 {1/(width + 1):.2%}" in description
    assert f"均匀参照为 {(width - 1)/(width + 1):.2%}" in description
    assert "期望覆盖率取决于路径数和收益分布" in description
    assert f"{scores[0]:.6g} 和 {scores[1]:.6g}" in description
    assert f"{expected_winner} 在这批股票周表现更好" in description
    assert "离散程度不足" not in description
    if width == 10:
        pit.loc[pit["rank"].eq(width // 2), "share"] -= .05
        pit.loc[pit["rank"].eq(1), "share"] += .05
        assert "与预测分布的离散程度不足一致" in calibration_description(summary, pit)
    summary["n_crps_pairs"] = 0
    assert "无法估计配对 CRPS" in calibration_description(summary, pit)
    assert "无法估计" in calibration_description(pd.Series({"n_scored": 0}), pd.DataFrame())
