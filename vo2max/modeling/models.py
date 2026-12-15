"""Model registry, hyperparameter grids, pipelines and the saveable model bundle."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, NuSVR
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

from vo2max import config
from vo2max.features import get_feature_names
from vo2max.metrics import regression_metrics

#: Estimators compared in the nested-CV hyperparameter search (notebook 3.0).
MODEL_REGISTRY: dict[str, type[BaseEstimator]] = {
    "Lasso": Lasso,
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "DecisionTreeRegressor": DecisionTreeRegressor,
    "ExtraTreeRegressor": ExtraTreeRegressor,
    "NuSVR": NuSVR,
    "LinearSVR": LinearSVR,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
    "BayesianRidge": BayesianRidge,
    "ARDRegression": ARDRegression,
    "ElasticNet": ElasticNet,
    "RandomForestRegressor": RandomForestRegressor,
}

#: Models that support ``predict(X, return_std=True)``.
BAYESIAN_MODELS = {"BayesianRidge", "ARDRegression"}

_KNN = {"imputer__n_neighbors": [3, 5, 7]}

#: Hyperparameter grids from notebook 3.0. Values that are always invalid in scikit-learn
#: (``NuSVR(kernel="precomputed")`` on tabular data, ``min_samples_split=1``) were removed;
#: they only ever scored NaN, so the selected parameters are unchanged.
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "Lasso": {**_KNN, "Regression__alpha": [0.0001, 0.001, 0.1, 1, 10, 100, 1000, 10000]},
    "LinearRegression": {**_KNN},
    "Ridge": {**_KNN, "Regression__alpha": [0.0001, 0.001, 0.1, 1, 10, 100, 1000, 10000]},
    "DecisionTreeRegressor": {
        **_KNN,
        "Regression__max_depth": [3, 5, 10],
        "Regression__min_samples_split": [3, 5, 10],
        "Regression__min_samples_leaf": [1, 2, 3, 4],
        "Regression__criterion": ["squared_error", "friedman_mse", "absolute_error", "poisson"],
    },
    "ExtraTreeRegressor": {
        **_KNN,
        "Regression__max_depth": [3, 5, 10],
        "Regression__splitter": ["random", "best"],
        "Regression__min_samples_split": [2, 5, 10],
        "Regression__min_samples_leaf": [1, 2, 3, 4],
    },
    "NuSVR": {
        **_KNN,
        "Regression__C": [0.1, 1, 10],
        "Regression__nu": [0.1, 0.5, 0.9],
        "Regression__kernel": ["linear", "poly", "rbf", "sigmoid"],
        "Regression__degree": [2, 3, 4],
        "Regression__gamma": ["scale", "auto"],
    },
    "LinearSVR": {
        **_KNN,
        "Regression__C": [0.1, 1, 10],
        "Regression__max_iter": [500, 1000, 1500],
        "Regression__loss": ["epsilon_insensitive", "squared_epsilon_insensitive"],
    },
    "HistGradientBoostingRegressor": {
        **_KNN,
        "Regression__max_iter": [100, 250, 500],
        "Regression__learning_rate": [0.001, 0.01, 0.1],
        "Regression__max_depth": [1, 3, 5],
    },
    "BayesianRidge": {
        **_KNN,
        "Regression__max_iter": [100, 300, 500],
        "Regression__alpha_1": [1e-6, 1e-5, 1e-4],
        "Regression__alpha_2": [1e-6, 1e-5, 1e-4],
        "Regression__lambda_1": [1e-6, 1e-5, 1e-4],
        "Regression__lambda_2": [1e-6, 1e-5, 1e-4],
    },
    "ARDRegression": {
        **_KNN,
        "Regression__max_iter": [150, 300, 450],
        "Regression__alpha_1": [1e-6, 1e-5, 1e-4],
        "Regression__alpha_2": [1e-6, 1e-5, 1e-4],
        "Regression__lambda_1": [1e-6, 1e-5, 1e-4],
        "Regression__lambda_2": [1e-6, 1e-5, 1e-4],
    },
    "ElasticNet": {
        **_KNN,
        "Regression__alpha": [0.1, 1, 10],
        "Regression__l1_ratio": [0.1, 0.5, 0.9],
        "Regression__max_iter": [500, 1000, 1500],
        "Regression__selection": ["cyclic", "random"],
    },
    "RandomForestRegressor": {
        **_KNN,
        "Regression__n_estimators": [50, 100, 200],
        "Regression__min_samples_split": [2, 3],
        "Regression__min_samples_leaf": [1, 2, 3],
        "Regression__max_features": ["sqrt", "log2", None],
        "Regression__max_depth": [4, 6, 8],
        "Regression__ccp_alpha": [0.0, 0.1, 0.5, 1.0],
        "Regression__criterion": ["squared_error", "absolute_error", "friedman_mse", "poisson"],
    },
}


def make_estimator(name: str, **params: Any) -> BaseEstimator:
    """Instantiate a registered estimator by name."""
    try:
        cls = MODEL_REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown estimator {name!r}; choose from {sorted(MODEL_REGISTRY)}") from None
    return cls(**params)


def build_pipeline(estimator: BaseEstimator, knn_k: int = 5) -> Pipeline:
    """KNN imputation → standardisation → regressor, as used for every model."""
    return Pipeline(
        [
            ("imputer", KNNImputer(n_neighbors=knn_k)),
            ("scaler", StandardScaler()),
            ("Regression", estimator),
        ]
    )


@dataclass
class NestedCVResult:
    """Outer-fold scores and the hyperparameters chosen in each fold."""

    scores: pd.DataFrame
    best_params: list[dict[str, Any]]
    most_common_params: dict[str, Any] = field(default_factory=dict)
    most_common_count: int = 0


def nested_cv(
    estimator: BaseEstimator,
    param_grid: dict[str, list],
    X: pd.DataFrame,
    y: pd.Series,
    groups,
    outer_splits: int = config.OUTER_CV_SPLITS,
    inner_splits: int = config.INNER_CV_SPLITS,
    scoring: str = "r2",
    n_jobs: int | None = None,
) -> NestedCVResult:
    """Grouped nested cross-validation: grid search inside, held-out scoring outside.

    Folds are grouped by patient so that repeated visits never straddle train and test.
    Each outer fold is scored with :func:`vo2max.metrics.regression_metrics`.
    """
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y), name=config.TARGET)
    groups = np.asarray(groups)

    outer_cv = GroupKFold(n_splits=outer_splits)
    inner_cv = GroupKFold(n_splits=inner_splits)
    rows, best_params = [], []

    for train_idx, test_idx in outer_cv.split(X, y, groups=groups):
        search = GridSearchCV(
            build_pipeline(clone(estimator)),
            param_grid,
            cv=inner_cv,
            scoring=scoring,
            n_jobs=n_jobs,
        )
        search.fit(X.iloc[train_idx], y.iloc[train_idx], groups=groups[train_idx])
        best_params.append(search.best_params_)

        X_val, y_val = X.iloc[test_idx], y.iloc[test_idx]
        y_pred = search.best_estimator_.predict(X_val)
        rows.append(regression_metrics(y_val, y_pred, X_val[config.BODYWEIGHT]))

    counter = Counter(frozenset(p.items()) for p in best_params)
    ((common, count),) = counter.most_common(1)
    return NestedCVResult(
        scores=pd.DataFrame(rows),
        best_params=best_params,
        most_common_params=dict(common),
        most_common_count=count,
    )


class VO2maxModel:
    """A fitted pipeline plus the metadata needed to use it safely at inference time."""

    def __init__(
        self,
        level: int,
        estimator: str,
        params: dict[str, Any] | None = None,
        knn_k: int = 5,
    ) -> None:
        self.level = level
        self.features = get_feature_names(level)
        self.estimator_name = estimator
        self.params = dict(params or {})
        self.knn_k = knn_k
        self.pipeline = build_pipeline(make_estimator(estimator, **self.params), knn_k=knn_k)
        self.metadata: dict[str, Any] = {}

    @classmethod
    def from_config(cls, level: int) -> VO2maxModel:
        """Build the final model for ``level`` from :data:`vo2max.config.FINAL_MODELS`."""
        spec = config.FINAL_MODELS[level]
        return cls(level, spec["estimator"], spec["params"], knn_k=spec["knn_k"])

    @property
    def supports_std(self) -> bool:
        return self.estimator_name in BAYESIAN_MODELS

    def fit(self, df: pd.DataFrame) -> VO2maxModel:
        """Fit on a long table containing the level's features and the target."""
        self.pipeline.fit(df[self.features], df[config.TARGET])
        self.metadata.update(
            n_train_rows=int(len(df)),
            n_train_patients=int(df[config.ID_COLUMN].nunique()) if config.ID_COLUMN in df else None,
            sklearn_version=sklearn.__version__,
        )
        return self

    def predict(self, X: pd.DataFrame, return_std: bool = False):
        """Predict absolute VO2max (ml/min); optionally also the predictive std (Bayesian models)."""
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise KeyError(f"Input is missing required level-{self.level} features: {missing}")
        X = X[self.features]
        if return_std:
            if not self.supports_std:
                raise ValueError(f"{self.estimator_name} does not provide predictive uncertainty.")
            return self.pipeline.predict(X, return_std=True)
        return self.pipeline.predict(X)

    def save(self, path: str | Path) -> Path:
        """Pickle the model with joblib.

        Warning: the fitted ``KNNImputer`` stores every training row, so the saved file
        contains patient-level data. Treat model files like the raw data (GDPR /
        helseforskningsloven) and do not share them outside approved storage.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> VO2maxModel:
        obj = joblib.load(path)
        if not isinstance(obj, VO2maxModel):
            raise TypeError(f"{path} does not contain a VO2maxModel (got {type(obj).__name__}).")
        return obj

    def __repr__(self) -> str:
        return (
            f"VO2maxModel(level={self.level}, estimator={self.estimator_name!r}, "
            f"knn_k={self.knn_k}, params={self.params})"
        )
