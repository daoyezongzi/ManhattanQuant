from hashlib import blake2b
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import chisquare


def pit_ranks(draws: np.ndarray, realized: np.ndarray, keys: pd.MultiIndex) -> np.ndarray:
    """返回低于观测值的样本数。并列时按股票和日期固定随机种子，均匀抽取名次。"""
    ranks = (draws < realized[:, None]).sum(axis=1)
    ties = (draws == realized[:, None]).sum(axis=1)
    for row in np.flatnonzero(ties):
        date, code = keys[row]
        key = f"T5-H5|{pd.Timestamp(date).date()}|{code}".encode()
        seed = int.from_bytes(blake2b(key, digest_size=8).digest(), "little")
        ranks[row] += np.random.default_rng(seed).integers(ties[row] + 1)
    return ranks


def _gaussian_crps(realized: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    score = np.abs(realized)
    positive = sigma > 0
    z = realized[positive] / sigma[positive]
    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    score[positive] = (realized[positive] * (2 * ndtr(z) - 1)
                       + sigma[positive] * (2 * density - 1 / np.sqrt(np.pi)))
    return score


def calibrate(panel: pd.DataFrame, samples_dir: Path) -> dict[str, pd.DataFrame]:
    """对样本外的有效信号按股票周等权汇总，CRPS 仅比较同时具有波动率的股票周。"""
    dates = panel.index.get_level_values("date")
    oos = (dates >= pd.Timestamp("2024-07-05")) & (dates <= pd.Timestamp("2026-08-07"))
    cohort = panel.loc[oos & panel["eligible"] & np.isfinite(panel["kronos_ret5"])]
    counts = None
    n_with_paths = n_incomplete = n_scored = n_covered = n_ties = n_paired = 0
    sum_empirical = sum_gaussian = 0.0
    for date, group in cohort.groupby(level="date", sort=True):
        path = samples_dir / f"{date:%Y-%m-%d}.samples.parquet"
        if not path.is_file():
            continue
        paths = pd.read_parquet(path, columns=["date", "code", "sample_id", "pred_close_h5"])
        if paths.empty:
            continue
        if not pd.to_datetime(paths["date"]).eq(date).all():
            raise ValueError(f"{path}: sample date does not match filename")
        wide = paths.pivot(index="code", columns="sample_id", values="pred_close_h5")
        width = int(wide.columns.max()) + 1
        if width not in (10, 20) or not wide.columns.equals(pd.Index(range(width))):
            raise ValueError(f"{path}: expected sample IDs 0..9 or 0..19")
        if counts is None:
            counts = np.zeros(width + 1, dtype=np.int64)
        elif counts.size != width + 1:
            raise ValueError(f"{path}: different ensemble sizes within H5")

        codes = group.index.get_level_values("code")
        present = codes.isin(wide.index)
        closes = wide.reindex(codes).to_numpy(dtype=float)
        complete = np.isfinite(closes).all(axis=1)
        n_with_paths += int(present.sum())
        n_incomplete += int((present & ~complete).sum())
        anchors = group["qfq_close_t"].to_numpy(dtype=float)
        targets = group["fwd_ret_5_close"].to_numpy(dtype=float)
        valid = complete & np.isfinite(anchors) & (anchors > 0) & np.isfinite(targets)
        if not valid.any():
            continue
        draws = closes[valid] / anchors[valid, None] - 1.0
        realized = targets[valid]
        ranks = pit_ranks(draws, realized, group.index[valid])
        counts += np.bincount(ranks, minlength=width + 1)
        n_scored += len(realized)
        n_ties += int((draws == realized[:, None]).any(axis=1).sum())
        ordered = np.sort(draws, axis=1)
        lower, upper = np.quantile(ordered, [0.1, 0.9], axis=1, method="linear")
        n_covered += int(((lower <= realized) & (realized <= upper)).sum())

        sigma = group["vol_20"].to_numpy(dtype=float)[valid] * np.sqrt(5.0)
        paired = np.isfinite(sigma) & (sigma >= 0)
        if paired.any():
            # 有序样本的加权和等于全部两两绝对差之和的一半。
            weights = 2 * np.arange(1, width + 1) - width - 1
            dispersion = ordered[paired] @ weights / width**2
            error = np.abs(ordered[paired] - realized[paired, None]).mean(axis=1)
            sum_empirical += (error - dispersion).sum()
            sum_gaussian += _gaussian_crps(realized[paired], sigma[paired]).sum()
            n_paired += int(paired.sum())

    if counts is None:
        counts = np.empty(0, dtype=np.int64)
    pit = pd.DataFrame({"rank": np.arange(counts.size), "count": counts})
    pit["expected"] = n_scored / counts.size if counts.size else np.nan
    pit["share"] = pit["count"] / n_scored if n_scored else np.nan
    statistic, p_value = chisquare(counts) if n_scored else (np.nan, np.nan)
    summary = pd.DataFrame([{
        "sample_count": counts.size - 1 if counts.size else np.nan,
        "n_eligible_with_signal": len(cohort), "n_missing_paths": len(cohort) - n_with_paths,
        "n_incomplete_paths": n_incomplete, "n_missing_target_or_anchor": n_with_paths - n_incomplete - n_scored,
        "n_scored": n_scored, "n_ties": n_ties, "chi2": statistic,
        "chi2_df": counts.size - 1 if counts.size else np.nan, "chi2_p": p_value,
        "coverage_80": n_covered / n_scored if n_scored else np.nan, "n_crps_pairs": n_paired,
        "crps_kronos": sum_empirical / n_paired if n_paired else np.nan,
        "crps_gaussian": sum_gaussian / n_paired if n_paired else np.nan,
    }])
    return {"h5_summary": summary, "h5_pit": pit}


def calibration_description(summary: pd.Series, pit: pd.DataFrame) -> str:
    if not summary["n_scored"]:
        return "样本外可用于校准的股票周为 0 个，PIT、区间覆盖率和 CRPS 均无法估计。"
    width = int(summary["sample_count"])
    shares = pit.set_index("rank")["share"].sort_index()
    middle = width // 2
    uniform = 1 / (width + 1)
    coverage = summary["coverage_80"]
    paragraphs = [
        f"在 {int(summary['n_scored']):,} 个股票周中，实际五日收盘收益有 {coverage:.2%} "
        f"位于预测的第 10 至第 90 百分位之间，与名义覆盖率 80% 相差 {(coverage - .8) * 100:+.2f} 个百分点"
        f"（实际减名义）。每个区间由 {width} 条路径线性插值得出，有限样本下的期望覆盖率取决于路径数和收益分布。",
        f"PIT 秩 0 和 {width} 的占比分别为 {shares.loc[0]:.2%} 和 {shares.loc[width]:.2%}，"
        f"离散均匀分布下各占 {uniform:.2%}。中间各秩（1 至 {width - 1}）合计占 "
        f"{shares.loc[1:width - 1].sum():.2%}，均匀参照为 {(width - 1) * uniform:.2%}。"
        f"其中秩 {middle} 占 {shares.loc[middle]:.2%}。",
    ]
    if coverage < .8 and shares.loc[0] > uniform and shares.loc[width] > uniform and shares.loc[middle] < uniform:
        paragraphs[-1] += "两端出现得较多，正中秩出现得较少，区间覆盖率也低于名义水平。这组结果与预测分布的离散程度不足一致。"
    paired = int(summary["n_crps_pairs"])
    if paired:
        kronos, gaussian = summary["crps_kronos"], summary["crps_gaussian"]
        if kronos == gaussian:
            comparison = "两者的平均得分相同"
        else:
            lower = "Kronos" if kronos < gaussian else "高斯基准"
            comparison = f"按平均 CRPS 越低越优的标准，{lower} 在这批股票周表现更好"
        paragraphs.append(f"在可配对的 {paired:,} 个股票周中，Kronos 和零均值高斯基准的平均 CRPS "
                          f"分别为 {kronos:.6g} 和 {gaussian:.6g}。{comparison}。")
    else:
        paragraphs.append("有有效波动率可供比较的股票周为 0 个，无法估计配对 CRPS。")
    return "\n\n".join(paragraphs)
