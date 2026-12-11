"""Smoke and value tests for vo2max.plots (non-interactive Agg backend)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from vo2max.plots import (  # noqa: E402
    bland_altman_stats,
    plot_bland_altman,
    plot_prediction_uncertainty,
    set_paper_style,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_bland_altman_stats_hand_computed():
    # diff = [1, 0, -1, 2] -> mean 0.5, sample SD sqrt(5/3)
    stats = bland_altman_stats([10, 12, 14, 16], [9, 12, 15, 14])
    sd = math.sqrt(5 / 3)
    assert stats["mean_diff"] == pytest.approx(0.5)
    assert stats["loa_lower"] == pytest.approx(0.5 - 1.96 * sd)
    assert stats["loa_upper"] == pytest.approx(0.5 + 1.96 * sd)


def test_plot_bland_altman():
    obs = np.array([2500.0, 3000.0, 3500.0, 4000.0])
    pred = np.array([2400.0, 3100.0, 3300.0, 4100.0])
    ax = plot_bland_altman(obs, pred, title="BA")
    assert ax.get_title() == "BA"
    stats = bland_altman_stats(obs, pred)
    hlines = sorted(line.get_ydata()[0] for line in ax.get_lines())
    np.testing.assert_allclose(hlines, sorted([stats["loa_lower"], stats["mean_diff"], stats["loa_upper"]]))
    offsets = ax.collections[0].get_offsets()
    np.testing.assert_allclose(offsets[:, 0], (obs + pred) / 2)
    np.testing.assert_allclose(offsets[:, 1], obs - pred)
    assert ax.get_legend() is not None


def test_plot_bland_altman_on_given_axes():
    _, ax = plt.subplots()
    assert plot_bland_altman([1, 2, 3], [1.1, 2.2, 2.7], ax=ax) is ax


def test_plot_prediction_uncertainty_sorts_by_prediction():
    y_pred = np.array([3.0, 1.0, 2.0])
    y_std = np.array([0.3, 0.1, 0.2])
    y_true = np.array([3.5, 0.5, 2.5])
    ax = plot_prediction_uncertainty(y_true, y_pred, y_std, title="Uncertainty")
    assert ax.get_title() == "Uncertainty"
    line = ax.get_lines()[0]
    np.testing.assert_allclose(line.get_ydata(), [1.0, 2.0, 3.0])
    scatter = [
        c for c in ax.collections if c.get_offsets().shape[0] == 3 and c.get_label().startswith("True")
    ]
    assert scatter
    np.testing.assert_allclose(scatter[0].get_offsets()[:, 1], [0.5, 2.5, 3.5])


def test_plot_prediction_uncertainty_without_title():
    ax = plot_prediction_uncertainty([1, 2], [1, 2], [0.1, 0.1])
    assert ax.get_title() == ""


def test_set_paper_style():
    with matplotlib.rc_context():
        set_paper_style()
        assert plt.rcParams["axes.labelsize"] == 9
        assert plt.rcParams["legend.fontsize"] == 8
