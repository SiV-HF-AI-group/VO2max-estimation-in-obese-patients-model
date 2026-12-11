"""Publication-style figures used in the analysis (uncertainty bands, Bland–Altman)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

VO2_LABEL = r"VO$_{2max}$ $(ml \cdot min^{-1})$"


def set_paper_style() -> None:
    """Compact, journal-style matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.linewidth": 0.8,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )


def bland_altman_stats(observed, predicted) -> dict[str, float]:
    """Mean difference (observed − predicted) and 95% limits of agreement."""
    diff = np.asarray(observed, dtype=float) - np.asarray(predicted, dtype=float)
    mean_diff = float(diff.mean())
    sd = float(diff.std(ddof=1))
    return {"mean_diff": mean_diff, "loa_lower": mean_diff - 1.96 * sd, "loa_upper": mean_diff + 1.96 * sd}


def plot_bland_altman(observed, predicted, ax=None, title: str = "Bland-Altman plot"):
    """Bland–Altman plot of observed vs predicted VO2max.

    The x-axis is the mean of observed and predicted values (classic Bland–Altman).
    """
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    stats = bland_altman_stats(observed, predicted)
    ax = ax or plt.subplots(figsize=(5, 4))[1]
    ax.scatter(
        (observed + predicted) / 2, observed - predicted, color="C1", alpha=0.7, s=20, edgecolor="none"
    )
    ax.axhline(stats["mean_diff"], color="C0", linestyle="--", linewidth=1.5, label="Mean difference")
    ax.axhline(stats["loa_upper"], color="red", linestyle="--", linewidth=1.5, label="Limits of agreement")
    ax.axhline(stats["loa_lower"], color="red", linestyle="--", linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel(r"Mean of observed and predicted ($ml \cdot min^{-1}$)")
    ax.set_ylabel(r"Observed − predicted ($ml \cdot min^{-1}$)")
    ax.legend()
    return ax


def plot_prediction_uncertainty(y_true, y_pred, y_std, ax=None, title: str | None = None):
    """Predictions sorted by value with a ±1σ band and the observed values as dots."""
    order = np.argsort(np.asarray(y_pred, dtype=float))
    y_pred = np.asarray(y_pred, dtype=float)[order]
    y_std = np.asarray(y_std, dtype=float)[order]
    y_true = np.asarray(y_true, dtype=float)[order]
    x = np.arange(len(y_pred))

    ax = ax or plt.subplots(figsize=(3.5, 2.5))[1]
    ax.plot(x, y_pred, "C0", label="Prediction")
    ax.fill_between(x, y_pred - y_std, y_pred + y_std, color="C0", alpha=0.25, label="Uncertainty (±1σ)")
    ax.scatter(x, y_true, s=20, color="C1", label=r"True VO$_{2max}$")
    ax.set_xlabel("Observations")
    ax.set_ylabel(VO2_LABEL)
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left")
    return ax
