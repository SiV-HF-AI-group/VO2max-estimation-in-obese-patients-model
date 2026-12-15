# Estimating VO<sub>2max</sub> in patients with obesity using machine learning: A retrospective observational cohort study

[![CI](https://github.com/SiV-HF-AI-group/VO2max-estimation-in-obese-patients-model/actions/workflows/ci.yml/badge.svg)](https://github.com/SiV-HF-AI-group/VO2max-estimation-in-obese-patients-model/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%89%A51.4-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Tested with pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Project template: cookiecutter data science](https://img.shields.io/badge/CCDS-project%20template-328F97?logo=cookiecutter)](https://cookiecutter-data-science.drivendata.org/)

Machine-learning models that estimate **VO<sub>2max</sub>** (cardiorespiratory fitness) in patients with obesity
from **non-exercise clinical variables**: age, sex, anthropometrics, blood pressure, heart rate and fat mass.
The models are developed on the **EGO** and **LEICO** cohorts and compared with the clinical **CERG** non-exercise equation
(Nes et al., 2011) and a mean-predicting baseline.

---

## Contents

- [Project structure](#project-structure)
- [Installation](#installation)
- [Data](#data)
- [Usage](#usage): [train](#train-and-evaluate), [tune](#hyperparameter-search), [predict](#inference)
- [Method overview](#method-overview)
- [Notebooks](#notebooks)
- [Testing](#testing)
- [Data protection and ethics](#data-protection-and-ethics)

## Project structure

The layout follows [cookiecutter-data-science](https://cookiecutter-data-science.drivendata.org/):

```
├── data/                      <- NOT under version control (patient data). Folders kept with .gitkeep
│   ├── raw/                   <- Original exports: EGO_export.csv, LEICO_export.csv
│   ├── interim/               <- Intermediate transformed data
│   ├── processed/             <- Final modelling tables (optional, --save-splits)
│   └── external/              <- Third-party data
├── models/                    <- Trained models (vo2max_level{1,2,3}.joblib), git-ignored
├── notebooks/                 <- Exploratory and analysis notebooks, numbered in run order
├── references/                <- Papers, data dictionaries and explanatory material
├── reports/                   <- Generated metrics tables and tuning results, git-ignored
│   └── figures/               <- Generated figures
├── tests/                     <- Unit and end-to-end tests (synthetic data only)
├── vo2max/                    <- Source code (importable Python package)
│   ├── config.py              <- Paths, column names, feature levels, final model settings
│   ├── dataset.py             <- Read cohort exports, wide→long reshape, merge, patient-level split
│   ├── features.py            <- Feature-level selection and derived variables (BMI, ml/kg/min)
│   ├── metrics.py             <- R², RMSE, MAE, MAPE, SEE, SEE%, bootstrap confidence intervals
│   ├── baselines.py           <- CERG non-exercise VO2peak equation (Nes et al., 2011)
│   ├── plots.py               <- Bland–Altman and prediction-uncertainty figures
│   └── modeling/
│       ├── models.py          <- Model registry, hyperparameter grids, nested CV, VO2maxModel
│       ├── train.py           <- CLI: fit + evaluate final models      (vo2max-train)
│       ├── tune.py            <- CLI: nested-CV hyperparameter search  (vo2max-tune)
│       └── predict.py         <- CLI: inference on new patients        (vo2max-predict)
├── .github/workflows/ci.yml   <- Lint + tests on Python 3.10–3.12
└── pyproject.toml             <- Package metadata, dependencies, tool configuration
```

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/SiV-HF-AI-group/VO2max-estimation-in-obese-patients-model.git
cd VO2max-estimation-in-obese-patients-model

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"              # package + test/lint tools
pip install -e ".[notebooks]"        # optional: extra packages used by the notebooks (shap, smogn, sdv, ...)
```

## Data

The cohort data are **not** included in this repository. Place the exports in `data/raw/`:

| File | Cohort | Visits (column suffix) | VO<sub>2</sub> column |
|---|---|---|---|
| `data/raw/EGO_export.csv` | EGO | `_B` (baseline), `_9`, `_17`, `_25` | `Vo2_L_min_peak` (L/min) |
| `data/raw/LEICO_export.csv` | LEICO | `_B` (baseline), `_12`, `_52` | `Vo2_ml_min` (ml/min) |

The exports are `;`-separated with a decimal comma and are in wide format (one row per patient). `vo2max.dataset` reshapes them
to one row per patient visit, converts EGO VO<sub>2</sub> to ml/min, drops visits without a VO<sub>2</sub> test and gives
every patient a unique `ID`. `Gender` is coded **0 = female, 1 = male**.

## Usage

The three command-line tools are installed with the package. Each can also be run as a module,
e.g. `python -m vo2max.modeling.train`. Run any of them with `--help` to see all options.

### Train and evaluate

```bash
vo2max-train --ego data/raw/EGO_export.csv --leico data/raw/LEICO_export.csv --levels 1 2 3
```

For each feature level this:

1. splits patients (not visits) into a development set (75%) and a held-out test set (25%), `seed=42`;
2. fits the final model configured in [`vo2max/config.py`](vo2max/config.py) (`FINAL_MODELS`) on the development set;
3. evaluates it on the test set with 1000 bootstrap resamples (mean and 95% CI), overall and by sex, next to a mean-predicting `DummyRegressor`;
4. writes `models/vo2max_level{N}.joblib` and `reports/metrics_level{N}.csv`.

The CERG equation is scored on the same test split (complete cases only; the number of rows used is reported) and
written to `reports/metrics_cerg.csv`. Useful options:

| Option | Effect |
|---|---|
| `--cluster-bootstrap` | Resample **patients** (with all their visits) instead of individual visits. The default matches the notebooks, but with repeated visits per patient it gives narrower, likely over-optimistic CIs. |
| `--cerg-pa 0` | PA-index used for CERG (default 0 = inactive). Fix it in advance; do not tune it on the test set. |
| `--no-cerg` | Skip the CERG baseline. |
| `--save-splits --processed-dir DIR` | Also write the dev/test tables (patient-level data) to `DIR`. |

### Hyperparameter search

```bash
vo2max-tune --levels 1 2 3                                   # all 12 candidate models
vo2max-tune --levels 3 --models ARDRegression BayesianRidge --n-jobs -1
```

Runs patient-grouped **nested cross-validation** (10 outer / 5 inner `GroupKFold`, R² scoring) on the development set
only. It writes per-fold scores to `reports/tuning/level{N}/<Model>.csv` and the most frequently selected hyperparameters
to `parameters.txt`. Use those to update `FINAL_MODELS` in `config.py`.

### Inference

```bash
vo2max-predict --model models/vo2max_level1.joblib --input new_patients.csv --output predictions.csv
```

The input CSV needs one row per patient visit with the model's feature columns (see the table below). Pass
`--sep ";" --decimal ","` for Norwegian-formatted files. Missing values are imputed by the model's KNN imputer. The output
adds `VO2max_pred_ml_min` and `VO2max_pred_ml_kg_min`. Bayesian models (ARD, Bayesian ridge) also add the predictive
standard deviation and a ±1.96σ interval.

From Python:

```python
import pandas as pd
from vo2max.modeling.models import VO2maxModel

model = VO2maxModel.load("models/vo2max_level1.joblib")
patients = pd.DataFrame({"Age": [45], "Gender": [0], "Height": [168.0], "Bodyweight": [112.0]})
mean, std = model.predict(patients, return_std=True)  # ml/min
```

## Method overview

**Feature levels**: clinical richness increases from level 1 to level 3.

| Level | Features | Final model (`config.FINAL_MODELS`) |
|---|---|---|
| 1 | Age, Gender, Height, Bodyweight | `ARDRegression`, KNN k = 3 |
| 2 | Level 1 + Hip, Waist, BP<sub>sys</sub>, BP<sub>dia</sub> | `BayesianRidge`, KNN k = 3 |
| 3 | Level 2 + HR<sub>rest</sub>, HR<sub>max</sub>, fat mass (FM<sub>kg</sub>) | `ARDRegression`, KNN k = 3 |

The level-3 metrics, SHAP values and figures in notebook 3.0 come from a different model: `BayesianRidge` with KNN
k = 5, saved as `ARD_level3.joblib`. To get level-3 results for the configured model, run `vo2max-train --levels 3`.

**Pipeline**: `KNNImputer → StandardScaler → regressor`. Twelve candidate regressors (linear, Bayesian, tree-based,
SVR, gradient boosting, random forest) are compared with nested CV.

**Target**: absolute VO<sub>2max</sub> in ml/min. Relative values (ml/kg/min) are derived by dividing by body weight.

**Metrics** ([`vo2max/metrics.py`](vo2max/metrics.py)): R², RMSE, MAE, MAPE, and the Standard Error of the Estimate
`SEE = sqrt(Σ(y − ŷ)² / (n − 2))` with `%SEE = 100 · SEE / mean(y)`. SEE and %SEE are computed both in ml/min and in ml/kg/min.

**CERG baseline** ([`vo2max/baselines.py`](vo2max/baselines.py)): the HUNT non-exercise equation of
[Nes et al. (2011)](https://doi.org/10.1249/MSS.0b013e31821d3f6f), Table 3:

| | Equation (VO<sub>2peak</sub>, ml·kg⁻¹·min⁻¹) |
|---|---|
| Men | 100.27 − 0.296·age − 0.369·WC − 0.155·RHR + 0.226·PA-index |
| Women | 74.736 − 0.247·age − 0.259·WC − 0.114·RHR + 0.198·PA-index |

PA-index information is not available in the EGO/LEICO exports, so by default it is set to 0 ("inactive"). A per-patient
index can be passed via `pa=`. The equation was derived in an apparently healthy population (mean WC ≈ 90 cm). Applying
it to patients with obesity extrapolates beyond that population.

## Notebooks

The notebooks are the original exploratory analysis, numbered in roughly the order they were run. Notebook names follow
the cookiecutter convention `<step>.<sub-step>-<description>.ipynb`. They predate the `vo2max` package and read the
exports from their working directory (`./EGO_export.csv`) and some write to network paths (`R:/...`), so update the paths
(e.g. to `../data/raw/` and `../reports/figures/`) before re-running them.

| Notebook | Description |
|---|---|
| [0.1-starter-read-data](notebooks/0.1-starter-read-data.ipynb) | Minimal example of loading the EGO/LEICO exports and reshaping the wide, multi-visit columns to long format (now `vo2max.dataset`). |
| [1.0-cerg-baseline](notebooks/1.0-cerg-baseline.ipynb) | CERG non-exercise equation as clinical baseline, evaluated with MAE, RMSE/SEE, R² and MAPE (now `vo2max.baselines`). |
| [1.1-initial-eda](notebooks/1.1-initial-eda.ipynb) | Exploratory analysis across cohorts; stratified splits; comparison of simple linear regressors. |
| [2.0-synthetic-data-experiments](notebooks/2.0-synthetic-data-experiments.ipynb) | Synthetic data augmentation (SMOGN, SMOTE, Gaussian copulas) and a broader suite of regressors. |
| [2.1-bootstrap-and-tuning-setup](notebooks/2.1-bootstrap-and-tuning-setup.ipynb) | Sets up the nested-CV grid search (KNNImputer → StandardScaler → regressor), t-SNE, and bootstrap CIs for the CERG baseline. |
| [3.0-model-development-and-test](notebooks/3.0-model-development-and-test.ipynb) | **Main notebook.** Nested-CV tuning of ~13 regressors × 3 feature levels, final ARD/Bayesian-ridge models, bootstrap CIs vs a dummy baseline, SHAP, Bland–Altman and uncertainty plots (now `vo2max.modeling`). |
| [4.0-analyze-hyperparameter-tuning](notebooks/4.0-analyze-hyperparameter-tuning.ipynb) | Aggregates the tuning CSVs (R², RMSE, MAE, MAPE, SEE) across models and levels into LaTeX tables. |
| [4.1-tsne-visualisation](notebooks/4.1-tsne-visualisation.ipynb) | t-SNE embedding of level-1 features coloured by VO<sub>2max</sub>. |
| [4.2-uncertainty-plot](notebooks/4.2-uncertainty-plot.ipynb) | Bayesian-ridge predictive standard deviation as per-patient uncertainty bands. |
| [9.0-tabnet-scratch](notebooks/9.0-tabnet-scratch.ipynb) | Incomplete scratch experiment with `TabNetRegressor`; not self-contained. |

## Testing

```bash
pytest                       # run the test suite
pytest --cov                 # with coverage
ruff check . && ruff format --check .
```

The tests use only **synthetic data** generated in [`tests/conftest.py`](tests/conftest.py) in the same wide,
`;`-separated, decimal-comma format as the real exports. They cover data reshaping, metrics, the CERG equation, model
fitting/saving/loading, nested CV and the train → predict command-line round trip. CI runs them on every push and pull request.

## Data protection and ethics

- The EGO and LEICO data are pseudonymised health data from research participants. They must not be committed to this
  repository or shared outside the approved project infrastructure. `.gitignore` excludes `data/`, `*.csv` (except test fixtures),
  `models/`, `reports/` and all `*.joblib`/`*.pkl` files.
- **Saved model files contain patient data.** The fitted `KNNImputer` stores every training row, so a `.joblib` file
  holds the development set. `.gitignore` excludes `*.joblib`/`*.pkl` everywhere. Do not share model files outside the
  approved storage unless this is covered by the project's approvals.
- Clear notebook outputs (e.g. `jupyter nbconvert --clear-output --inplace notebooks/*.ipynb` or
  [`nbstripout`](https://github.com/kynan/nbstripout)) before committing, so that tables of patient data are not stored in git.

## AI assistance

The restructuring of this repository into a Python package, the command-line scripts, the unit tests and this README were
drafted with the assistance of an AI coding assistant (Claude Code, Anthropic) and reviewed by the authors. The analysis
choices and results remain the responsibility of the authors.
