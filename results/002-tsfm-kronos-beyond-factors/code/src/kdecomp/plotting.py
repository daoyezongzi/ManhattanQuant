import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_results(tables, directory, forecast_label):
    removal = tables["single_removal"]
    order = removal.loc[removal.period.eq("oos")].sort_values("removed_share").factor
    positions = np.arange(len(order))
    periods = [("oos", "OOS", "#16647a", -.17), ("pre", "Pre-cutoff", "#af5a28", .17)]
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    for period, label, color, offset in periods:
        values = removal.loc[removal.period.eq(period)].set_index("factor").loc[order]
        ax.barh(positions + offset, values.removed_share, height=.31, label=label, color=color)
    ax.axvline(0, color=".4", linewidth=.8)
    ax.axvline(.5, color=".4", linestyle="--", linewidth=.8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    ax.set(yticks=positions, yticklabels=order, xlabel="Share of raw RankIC removed",
           title=f"{forecast_label} single-factor removal")
    ax.legend(loc="best")
    fig.savefig(directory / "single_factor_removal_share.png", dpi=180)
    plt.close(fig)

    coefficients = tables["coefficients"]
    fig, axes = plt.subplots(ncols=2, figsize=(12, 7.5), sharex=True, layout="constrained")
    for ax, model in zip(axes, ("base", "extended")):
        frame = coefficients.loc[coefficients.model.eq(model) & coefficients.factor.ne("const")]
        order = frame.loc[frame.period.eq("oos")].sort_values("mean").factor
        positions = np.arange(len(order))
        for period, label, color, offset in periods:
            values = frame.loc[frame.period.eq(period)].set_index("factor").loc[order]
            available = values["mean"].notna().to_numpy()
            ax.errorbar(values["mean"][available], positions[available] + offset,
                        xerr=1.96 * values.se[available], fmt="o", markersize=4, capsize=2,
                        color=color, label=label)
        ax.axvline(0, color=".4", linewidth=.8)
        ax.set(yticks=positions, yticklabels=order, title=model.capitalize(), xlabel="Standardized coefficient")
        ax.legend(loc="best")
    fig.suptitle(f"{forecast_label} factor coefficients with 95% Newey–West intervals")
    fig.savefig(directory / "factor_coefficients.png", dpi=180)
    plt.close(fig)
