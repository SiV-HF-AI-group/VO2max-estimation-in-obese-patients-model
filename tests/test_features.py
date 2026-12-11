"""Tests for vo2max.features and the feature-level configuration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vo2max import config
from vo2max.features import bmi, get_feature_names, relative_vo2, select_features, split_xy


@pytest.mark.parametrize("level", sorted(config.FEATURE_LEVELS))
def test_bodyweight_is_at_index_3_in_every_level(level):
    assert get_feature_names(level)[3] == config.BODYWEIGHT


def test_levels_are_nested_and_known():
    assert sorted(config.FEATURE_LEVELS) == [1, 2, 3]
    l1, l2, l3 = (set(get_feature_names(level)) for level in (1, 2, 3))
    assert l1 < l2 < l3
    # Every feature is available in the modelling table
    assert l3 <= set(config.MODEL_COLUMNS)
    assert config.TARGET not in l3
    assert config.ID_COLUMN not in l3


def test_get_feature_names_returns_a_copy():
    names = get_feature_names(1)
    names.append("Hacked")
    assert "Hacked" not in get_feature_names(1)
    assert "Hacked" not in config.FEATURE_LEVELS[1]


@pytest.mark.parametrize("level", [0, 4, "1", None])
def test_unknown_level_raises(level):
    with pytest.raises(ValueError, match="Unknown feature level"):
        get_feature_names(level)


def test_select_features_order_and_missing_columns(long_df):
    out = select_features(long_df, 2)
    assert list(out.columns) == config.FEATURE_LEVELS[2]

    with pytest.raises(KeyError, match="Waist"):
        select_features(long_df.drop(columns=["Waist"]), 3)


def test_split_xy(long_df):
    X, y = split_xy(long_df, 1)
    assert list(X.columns) == config.FEATURE_LEVELS[1]
    assert y.name == config.TARGET
    assert len(X) == len(y) == len(long_df)


def test_bmi_and_relative_vo2():
    assert bmi(200, 100) == pytest.approx(25.0)
    assert bmi(170, 120) == pytest.approx(120 / 1.7**2)
    np.testing.assert_allclose(bmi(np.array([180.0, 160.0]), np.array([81.0, 128.0])), [25.0, 50.0])

    assert relative_vo2(3000, 120) == pytest.approx(25.0)
    s = relative_vo2(pd.Series([2000.0, 3000.0]), pd.Series([100.0, 150.0]))
    np.testing.assert_allclose(s, [20.0, 20.0])
