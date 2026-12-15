"""Project-wide configuration: paths, column names, feature levels and final model settings.

Values here mirror the choices made in ``notebooks/3.0-model-development-and-test.ipynb``
so that the scripts reproduce the notebook analysis.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths (cookiecutter-data-science layout)
# --------------------------------------------------------------------------------------
#: Repository root. Correct for an editable install (``pip install -e .``); override with the
#: ``VO2MAX_PROJ_ROOT`` environment variable when the package is installed elsewhere.
PROJ_ROOT = Path(os.environ.get("VO2MAX_PROJ_ROOT", Path(__file__).resolve().parents[1]))

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"
REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_EGO_PATH = RAW_DATA_DIR / "EGO_export.csv"
DEFAULT_LEICO_PATH = RAW_DATA_DIR / "LEICO_export.csv"

# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------------------
# Raw cohort export format
# --------------------------------------------------------------------------------------
CSV_SEPARATOR = ";"
CSV_DECIMAL = ","
CSV_ENCODING = "unicode_escape"

#: Visit suffixes for each cohort's wide-format export (baseline + follow-ups).
COHORT_VISIT_SUFFIXES: dict[str, list[str]] = {
    "ego": ["_B", "_9", "_17", "_25"],
    "leico": ["_B", "_12", "_52"],
}

#: Time-invariant columns carried to every visit when reshaping wide -> long.
STATIC_COLUMNS = ["ID", "Age", "Gender", "Height"]

#: Baseline VO2 column used to drop patients without a baseline test.
COHORT_BASELINE_VO2_COLUMN = {
    "ego": "Vo2_L_min_peak_B",
    "leico": "Vo2_ml_min_B",
}

# --------------------------------------------------------------------------------------
# Columns / target
# --------------------------------------------------------------------------------------
ID_COLUMN = "ID"
TARGET = "Vo2_ml_min"  # absolute VO2max, ml/min
BODYWEIGHT = "Bodyweight"  # kg
SEX_COLUMN = "Gender"  # 0 = female, 1 = male (CERG coefficients follow this coding)

#: Columns kept after reshaping, in the order used throughout the notebooks.
MODEL_COLUMNS = [
    "ID",
    "Age",
    "Gender",
    "Height",
    "Bodyweight",
    "Waist",
    "Hip",
    "BP_sys",
    "BP_dia",
    "HR_rest",
    "HR_max",
    "FM_kg",
    TARGET,
]

#: Feature sets of increasing clinical richness.
#: NB: ``Bodyweight`` sits at index 3 in every level, which the per-kg SEE relies on.
FEATURE_LEVELS: dict[int, list[str]] = {
    1: ["Age", "Gender", "Height", "Bodyweight"],
    2: ["Age", "Gender", "Height", "Bodyweight", "Hip", "Waist", "BP_sys", "BP_dia"],
    3: [
        "Age",
        "Gender",
        "Height",
        "Bodyweight",
        "Waist",
        "Hip",
        "BP_sys",
        "BP_dia",
        "HR_rest",
        "HR_max",
        "FM_kg",
    ],
}

# --------------------------------------------------------------------------------------
# Final models per level (from the "Prediction on some samples" section of notebook 3.0)
# --------------------------------------------------------------------------------------
# Level 3: the researchers chose ARDRegression (2026-12-12), using the cell-140 settings
# ("Prediction on some samples", knn_k=3) below. Notebook 3.0 also contains two
# alternatives that were not chosen:
#   * cell 110: BayesianRidge(alpha_1=1e-6, alpha_2=1e-4, lambda_1=1e-4, lambda_2=1e-6,
#     max_iter=100), knn_k=5. That model produced the notebook's level-3 bootstrap metrics,
#     SHAP values and figures (saved as "ARD_level3.joblib" despite being BayesianRidge), so
#     those notebook numbers do not describe the model configured here;
#   * markdown cell 69: ARDRegression with max_iter=300 (alpha_1=1e-4, alpha_2=1e-5,
#     lambda_1=1e-6, lambda_2=1e-4).
# Level 1 follows the code (alpha_2=1e-4); markdown cell 69 records alpha_2=1e-6.
#: ``estimator`` is a key of :data:`vo2max.modeling.models.MODEL_REGISTRY`.
FINAL_MODELS: dict[int, dict] = {
    1: {
        "estimator": "ARDRegression",
        "knn_k": 3,
        "params": {
            "alpha_1": 1e-06,
            "alpha_2": 1e-04,
            "lambda_1": 1e-04,
            "lambda_2": 1e-06,
            "max_iter": 150,
        },
    },
    2: {
        "estimator": "BayesianRidge",
        "knn_k": 3,
        "params": {
            "alpha_1": 1e-06,
            "alpha_2": 1e-04,
            "lambda_1": 1e-04,
            "lambda_2": 1e-06,
            "max_iter": 100,
        },
    },
    3: {
        "estimator": "ARDRegression",
        "knn_k": 3,
        "params": {
            "alpha_1": 1e-04,
            "alpha_2": 1e-05,
            "lambda_1": 1e-04,
            "lambda_2": 1e-06,
            "max_iter": 150,
        },
    },
}

# Nested cross-validation settings
OUTER_CV_SPLITS = 10
INNER_CV_SPLITS = 5
TEST_SIZE = 0.25  # sklearn's train_test_split default, used in the notebooks
N_BOOTSTRAP = 1000
