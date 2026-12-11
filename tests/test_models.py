"""Tests for vo2max.modeling.models and vo2max.modeling.predict.predict_frame."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from vo2max import config
from vo2max.dataset import split_by_patient
from vo2max.features import split_xy
from vo2max.metrics import METRIC_NAMES
from vo2max.modeling.models import (
    BAYESIAN_MODELS,
    MODEL_REGISTRY,
    PARAM_GRIDS,
    VO2maxModel,
    build_pipeline,
    make_estimator,
    nested_cv,
)
from vo2max.modeling.predict import predict_frame


@pytest.fixture
def dev_test(long_df):
    return split_by_patient(long_df)


# --------------------------------------------------------------------------------------
# Registry / grids / pipeline
# --------------------------------------------------------------------------------------


def test_make_estimator_known_and_unknown():
    est = make_estimator("Ridge", alpha=3.0)
    assert isinstance(est, Ridge)
    assert est.alpha == 3.0
    with pytest.raises(ValueError, match="Unknown estimator"):
        make_estimator("XGBRegressor")


def test_bayesian_models_are_registered():
    assert BAYESIAN_MODELS <= set(MODEL_REGISTRY)


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_param_grid_keys_are_valid_pipeline_params(name):
    assert name in PARAM_GRIDS
    valid = build_pipeline(make_estimator(name)).get_params()
    for key, values in PARAM_GRIDS[name].items():
        assert key in valid, f"{name}: invalid grid key {key}"
        assert len(values) > 0


def test_build_pipeline_steps():
    pipe = build_pipeline(Ridge(), knn_k=4)
    assert [n for n, _ in pipe.steps] == ["imputer", "scaler", "Regression"]
    assert pipe.named_steps["imputer"].n_neighbors == 4


# --------------------------------------------------------------------------------------
# VO2maxModel
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("level", sorted(config.FINAL_MODELS))
def test_from_config(level):
    spec = config.FINAL_MODELS[level]
    model = VO2maxModel.from_config(level)
    assert model.level == level
    assert model.features == config.FEATURE_LEVELS[level]
    assert model.estimator_name == spec["estimator"]
    assert model.knn_k == spec["knn_k"]
    assert model.pipeline.named_steps["imputer"].n_neighbors == spec["knn_k"]
    reg_params = model.pipeline.named_steps["Regression"].get_params()
    for key, value in spec["params"].items():
        assert reg_params[key] == value
    assert "VO2maxModel(level=" in repr(model)


@pytest.mark.parametrize("level", sorted(config.FINAL_MODELS))
def test_fit_predict(level, dev_test):
    dev, test = dev_test
    model = VO2maxModel.from_config(level).fit(dev)
    pred = model.predict(test)
    assert pred.shape == (len(test),)
    assert np.isfinite(pred).all()
    assert model.metadata["n_train_rows"] == len(dev)
    assert model.metadata["n_train_patients"] == dev[config.ID_COLUMN].nunique()
    assert "sklearn_version" in model.metadata
    # The synthetic VO2 is learnable: clearly better than predicting the mean
    resid = test[config.TARGET] - pred
    assert (resid**2).sum() < ((test[config.TARGET] - dev[config.TARGET].mean()) ** 2).sum()


def test_predict_ignores_extra_columns_and_column_order(dev_test):
    dev, test = dev_test
    model = VO2maxModel.from_config(1).fit(dev)
    shuffled = test[list(reversed(test.columns))].assign(Extra=1.0)
    np.testing.assert_allclose(model.predict(shuffled), model.predict(test[model.features]))


@pytest.mark.parametrize("estimator", sorted(BAYESIAN_MODELS))
def test_return_std_for_bayesian_models(estimator, dev_test):
    dev, test = dev_test
    model = VO2maxModel(1, estimator).fit(dev)
    assert model.supports_std
    mean, std = model.predict(test, return_std=True)
    assert mean.shape == std.shape == (len(test),)
    assert (std > 0).all()
    np.testing.assert_allclose(mean, model.predict(test))


def test_return_std_raises_for_non_bayesian(dev_test):
    dev, test = dev_test
    model = VO2maxModel(1, "Ridge", {"alpha": 1.0}).fit(dev)
    assert not model.supports_std
    with pytest.raises(ValueError, match="does not provide predictive uncertainty"):
        model.predict(test, return_std=True)


def test_predict_missing_feature_raises(dev_test):
    dev, test = dev_test
    model = VO2maxModel.from_config(3).fit(dev)
    with pytest.raises(KeyError, match="FM_kg"):
        model.predict(test.drop(columns=["FM_kg"]))


def test_fit_without_id_column(dev_test):
    dev, _ = dev_test
    model = VO2maxModel(1, "LinearRegression").fit(dev.drop(columns=[config.ID_COLUMN]))
    assert model.metadata["n_train_patients"] is None


def test_unknown_estimator_or_level():
    with pytest.raises(ValueError):
        VO2maxModel(1, "NotAModel")
    with pytest.raises(ValueError):
        VO2maxModel(9, "Ridge")


def test_save_load_roundtrip(tmp_path, dev_test):
    dev, test = dev_test
    model = VO2maxModel.from_config(2).fit(dev)
    path = model.save(tmp_path / "nested" / "dir" / "model.joblib")
    assert path.exists()

    loaded = VO2maxModel.load(path)
    assert isinstance(loaded, VO2maxModel)
    assert loaded.features == model.features
    assert loaded.estimator_name == model.estimator_name
    assert loaded.metadata == model.metadata
    np.testing.assert_array_equal(loaded.predict(test), model.predict(test))
    m1, s1 = model.predict(test, return_std=True)
    m2, s2 = loaded.predict(test, return_std=True)
    np.testing.assert_array_equal(m1, m2)
    np.testing.assert_array_equal(s1, s2)


def test_load_rejects_other_objects(tmp_path):
    path = tmp_path / "not_a_model.joblib"
    joblib.dump({"level": 1}, path)
    with pytest.raises(TypeError, match="does not contain a VO2maxModel"):
        VO2maxModel.load(path)


# --------------------------------------------------------------------------------------
# nested_cv
# --------------------------------------------------------------------------------------


def test_nested_cv_small_grid(dev_test):
    dev, _ = dev_test
    # Per-kg metrics need Bodyweight on every scored row (NaN otherwise; see test_metrics).
    dev = dev.dropna(subset=[config.BODYWEIGHT])
    X, y = split_xy(dev, 1)
    grid = {"imputer__n_neighbors": [3], "Regression__alpha": [0.1, 10.0]}
    result = nested_cv(Ridge(), grid, X, y, groups=dev[config.ID_COLUMN], outer_splits=3, inner_splits=2)

    assert isinstance(result.scores, pd.DataFrame)
    assert len(result.scores) == 3
    assert list(result.scores.columns) == METRIC_NAMES
    assert result.scores.notna().all().all()

    assert len(result.best_params) == 3
    for params in result.best_params:
        assert set(params) == set(grid)
        assert params["Regression__alpha"] in grid["Regression__alpha"]
    assert result.most_common_params in result.best_params
    assert 1 <= result.most_common_count <= 3
    assert result.most_common_count == result.best_params.count(result.most_common_params)


def test_nested_cv_outer_folds_are_grouped_by_patient(dev_test, monkeypatch):
    """Every outer test fold must contain whole patients only."""
    from vo2max.modeling import models as models_mod

    dev, _ = dev_test
    X, y = split_xy(dev, 1)
    groups = dev[config.ID_COLUMN].to_numpy()
    seen_test_groups = []

    real_metrics = models_mod.regression_metrics

    def spy(y_true, y_pred, bodyweight):
        seen_test_groups.append(set(groups[bodyweight.index]))
        return real_metrics(y_true, y_pred, bodyweight)

    monkeypatch.setattr(models_mod, "regression_metrics", spy)
    nested_cv(Ridge(), {"imputer__n_neighbors": [3]}, X, y, groups=groups, outer_splits=3, inner_splits=2)
    assert len(seen_test_groups) == 3
    # Outer test folds partition the patients
    for i in range(3):
        for j in range(i + 1, 3):
            assert seen_test_groups[i].isdisjoint(seen_test_groups[j])
    assert set().union(*seen_test_groups) == set(groups)


def test_nested_cv_does_not_mutate_estimator(dev_test):
    dev, _ = dev_test
    X, y = split_xy(dev, 1)
    est = Ridge(alpha=5.0)
    nested_cv(est, {"Regression__alpha": [0.1, 1.0]}, X, y, dev[config.ID_COLUMN], 3, 2)
    assert est.alpha == 5.0
    assert not hasattr(est, "coef_")


# --------------------------------------------------------------------------------------
# predict_frame
# --------------------------------------------------------------------------------------


def test_predict_frame_bayesian_columns(dev_test):
    dev, test = dev_test
    model = VO2maxModel.from_config(1).fit(dev)
    before = test.copy()
    out = predict_frame(model, test)

    pd.testing.assert_frame_equal(test, before)  # input untouched
    new_cols = [c for c in out.columns if c not in test.columns]
    assert new_cols == [
        "VO2max_pred_ml_min",
        "VO2max_std_ml_min",
        "VO2max_lower95_ml_min",
        "VO2max_upper95_ml_min",
        "VO2max_pred_ml_kg_min",
    ]
    assert len(out) == len(test)
    assert (out["VO2max_lower95_ml_min"] < out["VO2max_pred_ml_min"]).all()
    assert (out["VO2max_pred_ml_min"] < out["VO2max_upper95_ml_min"]).all()
    np.testing.assert_allclose(
        out["VO2max_upper95_ml_min"] - out["VO2max_pred_ml_min"], 1.96 * out["VO2max_std_ml_min"]
    )
    np.testing.assert_allclose(
        out["VO2max_pred_ml_kg_min"], out["VO2max_pred_ml_min"] / test[config.BODYWEIGHT]
    )


def test_predict_frame_without_std(dev_test):
    dev, test = dev_test
    bayes = VO2maxModel.from_config(1).fit(dev)
    ridge = VO2maxModel(1, "Ridge").fit(dev)
    for model, with_std in [(bayes, False), (ridge, True)]:
        out = predict_frame(model, test, with_std=with_std)
        new_cols = [c for c in out.columns if c not in test.columns]
        assert new_cols == ["VO2max_pred_ml_min", "VO2max_pred_ml_kg_min"]
        np.testing.assert_allclose(out["VO2max_pred_ml_min"], model.predict(test))
