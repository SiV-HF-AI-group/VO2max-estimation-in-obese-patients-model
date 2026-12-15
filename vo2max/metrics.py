"""Evaluation metrics, including the Standard Error of the Estimate and bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

from vo2max import config

METRIC_NAMES = ["r2", "rmse", "mae", "mape", "see", "see_ml", "see_pct", "see_ml_pct"]


def standard_error_of_estimate(y_true, y_pred) -> float:
    """Standard Error of the Estimate, ``sqrt(sum(residual²) / (n - 2))``.

    Raises
    ------
    ValueError
        If fewer than three observations are given.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n <= 2:
        raise ValueError("At least 3 data points are required to compute SEE (n > 2).")
    residuals = y_true - y_pred
    return float(np.sqrt(np.sum(residuals**2) / (n - 2)))


def standard_error_of_estimate_with_percentage(y_true, y_pred) -> tuple[float, float]:
    """Return ``(SEE, SEE%)`` where ``SEE% = 100 * SEE / mean(y_true)``."""
    see = standard_error_of_estimate(y_true, y_pred)
    mean_y = float(np.mean(np.asarray(y_true, dtype=float)))
    see_percent = (see / mean_y) * 100 if mean_y != 0 else float("inf")
    return see, see_percent


def regression_metrics(y_true, y_pred, bodyweight) -> dict[str, float]:
    """Compute all reported metrics for absolute VO2 (ml/min) predictions.

    ``see_ml`` and ``see_ml_pct`` are computed on relative VO2 (ml/kg/min), dividing both
    observed and predicted values by the *measured* ``bodyweight``. Rows without a measured
    body weight are left out of these two metrics only (in the notebooks they made the whole
    fold NaN). With fewer than 3 such rows the two metrics are ``NaN``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    bw = np.asarray(bodyweight, dtype=float)
    see, see_pct = standard_error_of_estimate_with_percentage(y_true, y_pred)
    has_bw = np.isfinite(bw) & (bw > 0)
    if has_bw.sum() > 2:
        see_ml, see_ml_pct = standard_error_of_estimate_with_percentage(
            y_true[has_bw] / bw[has_bw], y_pred[has_bw] / bw[has_bw]
        )
    else:
        see_ml = see_ml_pct = float("nan")
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "see": see,
        "see_ml": see_ml,
        "see_pct": see_pct,
        "see_ml_pct": see_ml_pct,
    }


def bootstrap_all_metrics(
    testdata: pd.DataFrame,
    model,
    n_iterations: int = config.N_BOOTSTRAP,
    feature_columns: list[str] | None = None,
    target: str = config.TARGET,
    random_state: int | np.random.Generator | None = config.SEED,
    cluster_column: str | None = None,
) -> dict[str, np.ndarray]:
    """Bootstrap the held-out test set (sampled with replacement) and score ``model``.

    Parameters
    ----------
    testdata:
        Test rows containing the features, ``Bodyweight`` and the target.
    model:
        Any object with ``predict(X)``.
    feature_columns:
        Columns passed to ``model.predict``. Defaults to every column except the target
        (and ``ID`` if present).
    random_state:
        Seed or generator for resampling, so results are reproducible.
    cluster_column:
        If given (e.g. ``"ID"``), resample *patients* with replacement and keep all of
        each sampled patient's visits (cluster bootstrap). If ``None`` (default), rows/visits
        are resampled independently, as in the original notebook. With repeated visits per
        patient, the default gives narrower, likely over-optimistic intervals.
    """
    rng = np.random.default_rng(random_state)
    if feature_columns is None:
        feature_columns = [c for c in testdata.columns if c not in (target, config.ID_COLUMN)]

    if cluster_column is not None:
        positions = pd.Series(np.arange(len(testdata))).groupby(testdata[cluster_column].to_numpy())
        clusters = [idx.to_numpy() for _, idx in positions]

    results: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    n = len(testdata)
    for _ in range(n_iterations):
        if cluster_column is None:
            rows = rng.integers(0, n, size=n)
        else:
            picked = rng.integers(0, len(clusters), size=len(clusters))
            rows = np.concatenate([clusters[i] for i in picked])
        sample = testdata.iloc[rows]
        y_pred = model.predict(sample[feature_columns])
        scores = regression_metrics(sample[target], y_pred, sample[config.BODYWEIGHT])
        for name, value in scores.items():
            results[name].append(value)
    return {name: np.asarray(values) for name, values in results.items()}


def summarize(metric_array) -> dict[str, float]:
    """Mean and percentile 95% interval of a bootstrap distribution."""
    arr = np.asarray(metric_array, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "lower_95": float(np.percentile(arr, 2.5)),
        "upper_95": float(np.percentile(arr, 97.5)),
    }


def summarize_bootstrap(results: dict[str, np.ndarray]) -> pd.DataFrame:
    """Summarise every metric of :func:`bootstrap_all_metrics` into a tidy table."""
    return pd.DataFrame({name: summarize(values) for name, values in results.items()}).T
