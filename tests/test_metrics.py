"""Tests for vo2max.metrics (SEE, regression metrics, bootstrap)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from vo2max import config
from vo2max.metrics import (
    METRIC_NAMES,
    bootstrap_all_metrics,
    regression_metrics,
    standard_error_of_estimate,
    standard_error_of_estimate_with_percentage,
    summarize,
    summarize_bootstrap,
)

Y = [3, 4, 5, 6, 7]
PRED = [2.8, 4.1, 5.2, 5.8, 7.3]
# residuals 0.2, -0.1, -0.2, 0.2, -0.3 -> SS = 0.22; SEE = sqrt(0.22 / (5 - 2))
SEE_EXPECTED = math.sqrt(0.22 / 3)  # 0.270801...
SEE_PCT_EXPECTED = 100 * SEE_EXPECTED / 5.0  # mean(y) = 5 -> 5.41603...


def test_see_hand_computed():
    assert standard_error_of_estimate(Y, PRED) == pytest.approx(SEE_EXPECTED)
    assert SEE_EXPECTED == pytest.approx(0.2708013, abs=1e-6)


def test_see_with_percentage_hand_computed():
    see, see_pct = standard_error_of_estimate_with_percentage(Y, PRED)
    assert see == pytest.approx(SEE_EXPECTED)
    assert see_pct == pytest.approx(SEE_PCT_EXPECTED)
    assert see_pct == pytest.approx(5.416026, abs=1e-5)


def test_see_perfect_prediction_is_zero():
    assert standard_error_of_estimate(Y, Y) == 0.0


@pytest.mark.parametrize("n", [0, 1, 2])
def test_see_requires_more_than_two_points(n):
    with pytest.raises(ValueError, match="n > 2"):
        standard_error_of_estimate(Y[:n], PRED[:n])


def test_see_pct_zero_mean_is_inf():
    _, pct = standard_error_of_estimate_with_percentage([-1, 0, 1], [0, 0, 0])
    assert math.isinf(pct)


def test_regression_metrics_keys_and_values():
    bw = [2.0] * 5
    m = regression_metrics(Y, PRED, bw)
    assert list(m) == METRIC_NAMES
    assert all(isinstance(v, float) for v in m.values())

    assert m["see"] == pytest.approx(SEE_EXPECTED)
    assert m["see_pct"] == pytest.approx(SEE_PCT_EXPECTED)
    # Constant bodyweight: relative SEE scales by 1/bw, SEE% is scale invariant
    assert m["see_ml"] == pytest.approx(SEE_EXPECTED / 2)
    assert m["see_ml_pct"] == pytest.approx(SEE_PCT_EXPECTED)

    assert m["mae"] == pytest.approx(np.mean([0.2, 0.1, 0.2, 0.2, 0.3]))
    assert m["rmse"] == pytest.approx(math.sqrt(0.22 / 5))
    assert m["r2"] == pytest.approx(1 - 0.22 / 10)
    assert m["mape"] == pytest.approx(np.mean([0.2 / 3, 0.1 / 4, 0.2 / 5, 0.2 / 6, 0.3 / 7]))


def test_regression_metrics_per_kg_uses_individual_bodyweight():
    y = np.array([3000.0, 2500.0, 4000.0, 3500.0])
    p = np.array([2900.0, 2700.0, 3800.0, 3600.0])
    bw = np.array([100.0, 125.0, 160.0, 140.0])
    m = regression_metrics(y, p, bw)
    assert m["see_ml"] == pytest.approx(standard_error_of_estimate(y / bw, p / bw))


def test_missing_bodyweight_is_excluded_from_per_kg_metrics_only():
    """Rows without measured Bodyweight are dropped from see_ml/see_ml_pct (notebook gave NaN)."""
    m = regression_metrics(Y, PRED, [2.0, np.nan, 2.0, 2.0, 2.0])
    assert m["see"] == pytest.approx(SEE_EXPECTED)
    keep = [0, 2, 3, 4]
    expected = regression_metrics(np.asarray(Y)[keep], np.asarray(PRED)[keep], [2.0] * 4)
    assert m["see_ml"] == pytest.approx(expected["see_ml"])
    assert m["see_ml_pct"] == pytest.approx(expected["see_ml_pct"])


def test_per_kg_metrics_nan_when_fewer_than_three_bodyweights():
    m = regression_metrics(Y, PRED, [2.0, np.nan, np.nan, np.nan, 2.0])
    assert math.isnan(m["see_ml"])
    assert math.isnan(m["see_ml_pct"])


class _LinearModel:
    """Minimal predict()-only model; records the columns it was given."""

    def __init__(self):
        self.seen_columns = None

    def predict(self, X):
        self.seen_columns = list(X.columns)
        return 25.0 * X[config.BODYWEIGHT].to_numpy() + 300.0


@pytest.fixture
def testdata():
    rng = np.random.default_rng(0)
    n = 30
    bw = rng.normal(110, 15, n)
    return pd.DataFrame(
        {
            config.ID_COLUMN: np.arange(n),
            "Age": rng.integers(20, 70, n),
            config.BODYWEIGHT: bw,
            config.TARGET: 25.0 * bw + 300.0 + rng.normal(0, 200, n),
        }
    )


def test_bootstrap_shapes_and_default_features(testdata):
    model = _LinearModel()
    res = bootstrap_all_metrics(testdata, model, n_iterations=15, random_state=1)
    assert list(res) == METRIC_NAMES
    for values in res.values():
        assert isinstance(values, np.ndarray)
        assert values.shape == (15,)
        assert np.isfinite(values).all()
    # Default feature columns exclude the target and ID
    assert model.seen_columns == ["Age", config.BODYWEIGHT]


def test_bootstrap_explicit_feature_columns(testdata):
    model = _LinearModel()
    bootstrap_all_metrics(testdata, model, n_iterations=2, feature_columns=[config.BODYWEIGHT])
    assert model.seen_columns == [config.BODYWEIGHT]


def test_bootstrap_is_reproducible(testdata):
    a = bootstrap_all_metrics(testdata, _LinearModel(), n_iterations=20, random_state=7)
    b = bootstrap_all_metrics(testdata, _LinearModel(), n_iterations=20, random_state=7)
    c = bootstrap_all_metrics(testdata, _LinearModel(), n_iterations=20, random_state=8)
    for name in METRIC_NAMES:
        np.testing.assert_array_equal(a[name], b[name])
    assert not np.array_equal(a["mae"], c["mae"])


def test_bootstrap_resamples_rows(testdata):
    """Bootstrap metrics vary between iterations (rows are resampled with replacement)."""
    res = bootstrap_all_metrics(testdata, _LinearModel(), n_iterations=20, random_state=0)
    assert res["mae"].std() > 0


def test_summarize_percentiles():
    s = summarize(np.arange(101))
    assert s == {"mean": 50.0, "lower_95": 2.5, "upper_95": 97.5}


def test_summarize_bootstrap_table():
    res = {"r2": np.arange(101.0), "mae": np.full(10, 3.0)}
    table = summarize_bootstrap(res)
    assert list(table.index) == ["r2", "mae"]
    assert list(table.columns) == ["mean", "lower_95", "upper_95"]
    assert table.loc["r2", "upper_95"] == pytest.approx(97.5)
    assert table.loc["mae"].tolist() == [3.0, 3.0, 3.0]
