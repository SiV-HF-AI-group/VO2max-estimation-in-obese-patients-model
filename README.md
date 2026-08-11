# Estimating VO2max in patients with obesity using machine learning
## A retrospective observational cohort study

Machine learning models for estimating VO2max (cardiorespiratory fitness) in obese patients from non-exercise clinical variables (age, anthropometrics, blood pressure, resting/max heart rate), built on the EGO, LEICO, and LIFETIME cohorts.

## Notebooks

The pipeline runs roughly in this order: data loading → EDA / baseline models → synthetic data experiments → hyperparameter tuning → results analysis → interpretability / uncertainty visualization.

| Notebook | Description |
|---|---|
| [Starter code - read data.ipynb](<Starter code - read data.ipynb>) | Minimal tutorial notebook showing how to load the raw EGO/LEICO CSVs and reshape their wide, multi-timepoint columns (baseline + follow-up visits) into a long format. No modeling — the reshape logic here is reused throughout the other notebooks. |
| [CERG VO2max calculation.ipynb](<CERG VO2max calculation.ipynb>) | Implements the CERG non-exercise VO2max prediction equation (from age, waist circumference, and resting heart rate, separately for men/women) as a clinical baseline, and evaluates it against measured VO2max using MAE, RMSE/SEE, R², and MAPE. |
| [Ego Leico Lifetime Initial EDA.ipynb](<Ego Leico Lifetime Initial EDA.ipynb>) | Exploratory data analysis across the EGO, LEICO, and LIFETIME cohorts: cleans Norwegian-formatted columns, builds stratified train/test splits, and compares several linear/simple regressors (OLS, Ridge, Lasso, ElasticNet, ARD, Bayesian Ridge, MLP) via cross-validated MAE/R². Ends by pickling a final `LinearRegression` model. |
| [Ego Leico Lifetime generate fake data.ipynb](<Ego Leico Lifetime generate fake data.ipynb>) | Experiments with synthetic data generation (SMOGN, SMOTE, Gaussian copulas) to address class imbalance in VO2max values, then re-runs a broader suite of regressors (RandomForest, SVR, HistGradientBoosting, VotingRegressor, etc.) on the augmented data. |
| [Bootstrap and other things.ipynb](<Bootstrap and other things.ipynb>) | Broad experimentation notebook: merges EGO/LEICO data, sets up the nested-CV grid-search pipeline (KNNImputer → StandardScaler → Regressor) used for hyperparameter tuning across three feature "levels", runs a t-SNE visualization, and bootstrap-resamples the CERG baseline to get confidence intervals on MAE/R². |
| [Model development and test.ipynb](<Model development and test.ipynb>) | The main, most comprehensive notebook. Runs nested-CV hyperparameter tuning across ~13 regressors and three feature-richness levels (Level 1: basic anthropometrics → Level 2: + waist/hip/BP → Level 3: + heart rate/fat mass), fits final ARDRegression/BayesianRidge models, evaluates them with bootstrap confidence intervals against a dummy baseline, and adds SHAP feature importance, Bland-Altman plots, and per-patient uncertainty visualizations. Persists the final Level-3 model via joblib. |
| [Analyze results of hyperparameter tuning.ipynb](<Analyze results of hyperparameter tuning.ipynb>) | Post-hoc analysis of the CSV outputs produced by the tuning notebooks: aggregates R², RMSE, MAE, MAPE, and SEE across models and feature levels, and formats the results into LaTeX tables for reporting. |
| [t-SNE.ipynb](<t-SNE.ipynb>) | Applies t-SNE to the Level-1 anthropometric features to produce a 2D embedding of patients, colored by VO2max, to visually check whether simple features separate by fitness level. |
| [Uncertainty plot test.ipynb](<Uncertainty plot test.ipynb>) | Trains a `BayesianRidge` model and uses its predictive standard deviation to plot per-patient VO2max estimates with uncertainty bands/error bars. |
| [TabNet.ipynb](TabNet.ipynb) | Short, incomplete scratch notebook experimenting with a `TabNetRegressor` (deep learning tabular model) as an alternative modeling approach. Depends on objects defined in other notebooks and is not self-contained. |

## Data

The notebooks expect access to three clinical cohorts (not included in this repo): **EGO**, **LEICO**, and **LIFETIME**, typically read from local CSV exports (e.g. `EGO_export.csv`, `LEICO_export.csv`) or a shared network path.
