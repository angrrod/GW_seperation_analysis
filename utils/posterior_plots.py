import corner
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .utils import createCornerPlot


def plot_corner_overlay(
    posteriors, parameters, truths, colors, *, labels=None, levels=(0.68, 0.95),
    range_quantiles=None,
):
    """Overlay posterior DataFrames and injection points on shared corner axes."""
    parameters = list(parameters)
    if range_quantiles is None:
        limits = pd.concat([draws.loc[:, parameters] for draws in posteriors.values()])
        limits = limits.agg(["min", "max"]).to_numpy()
    else:
        # Set the axes from each run's posterior bulk so that low-weight
        # nested draws far out in the prior do not dominate the display.
        limits = np.vstack([
            np.asarray([
                corner.quantile(draws[key], range_quantiles, weights=draws.get("weights"))
                for key in parameters
            ]).T
            for draws in posteriors.values()
        ])
    if len(truths):
        limits = np.vstack([limits, truths])
    lower, upper = limits.min(axis=0), limits.max(axis=0)
    width = upper - lower
    padding = 0.02 * np.where(width > 0, width, np.maximum(np.abs(lower), 1.0))
    ranges = list(zip(lower - padding, upper + padding))

    fig = None
    handles = []
    ndim = len(parameters)
    diagonal_limits = np.zeros(ndim)
    for (label, draws), color in zip(posteriors.items(), colors, strict=True):
        weights = draws["weights"].to_numpy(dtype=float) if "weights" in draws else None
        fig = createCornerPlot(
            draws.loc[:, parameters].to_numpy(), labels if labels is not None else parameters,
            color, fig, None, weights=weights, range=ranges, bins=40, smooth=1.0, levels=levels,
            plot_datapoints=False, plot_density=False, no_fill_contours=True,
        )
        # corner resets the marginal heights when an explicit range is supplied.
        diagonal_axes = fig.axes[::ndim + 1]
        diagonal_limits = np.maximum(diagonal_limits, [ax.get_ylim()[1] for ax in diagonal_axes])
        if weights is not None:
            ess = weights.sum() ** 2 / np.sum(weights ** 2)
            label = f"{label} (ESS {ess:.1f})"
        handles.append(Line2D([], [], color=color, label=label))

    for ax, upper in zip(diagonal_axes, diagonal_limits, strict=True):
        ax.set_ylim(0, upper)
    for truth in truths:
        if ndim == 1:
            diagonal_axes[0].axvline(truth[0], color="0.5", linestyle="--")
        else:
            corner.overplot_lines(fig, truth, color="0.5", linestyle="--")
    if len(truths):
        handles.append(Line2D([], [], color="0.5", linestyle="--", label="Injection"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.96, 0.96))
    return fig
