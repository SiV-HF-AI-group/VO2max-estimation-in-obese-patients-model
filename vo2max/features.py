"""Feature selection and simple derived variables."""

from __future__ import annotations

import pandas as pd

from vo2max import config


def get_feature_names(level: int) -> list[str]:
    """Return the feature columns for a feature level (1, 2 or 3)."""
    try:
        return list(config.FEATURE_LEVELS[level])
    except KeyError:
        raise ValueError(
            f"Unknown feature level {level!r}; expected one of {sorted(config.FEATURE_LEVELS)}"
        ) from None


def select_features(df: pd.DataFrame, level: int) -> pd.DataFrame:
    """Select the feature columns for ``level``, raising a clear error if any are missing."""
    features = get_feature_names(level)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for level {level}: {missing}")
    return df[features]


def split_xy(df: pd.DataFrame, level: int) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` for a feature level, with ``y`` the absolute VO2max in ml/min."""
    return select_features(df, level), df[config.TARGET]


def bmi(height_cm, weight_kg):
    """Body-mass index (kg/m²) from height in cm and weight in kg."""
    return weight_kg / (height_cm * height_cm * 0.0001)


def relative_vo2(vo2_ml_min, bodyweight_kg):
    """Convert absolute VO2 (ml/min) to relative VO2 (ml/kg/min)."""
    return vo2_ml_min / bodyweight_kg
