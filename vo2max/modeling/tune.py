"""Nested, patient-grouped cross-validated hyperparameter search over all candidate models.

Example
-------
    vo2max-tune --levels 1 2 3 --models ARDRegression BayesianRidge Ridge

Writes ``reports/tuning/level{N}/<Model>.csv`` (one row per outer fold) and a
``parameters.txt`` with the most frequently selected hyperparameters per model, matching
the outputs that ``notebooks/4.0-analyze-hyperparameter-tuning.ipynb`` reads.

Unlike the notebook, stochastic estimators (trees, forests, LinearSVR, ElasticNet with
``selection="random"``) get ``random_state=--seed``, so their tuning results are reproducible.
They can therefore differ slightly from the notebook's ``outputs_*`` files. The final
Bayesian/linear models are deterministic and are not affected.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from vo2max import config
from vo2max.dataset import load_dataset, split_by_patient
from vo2max.features import split_xy
from vo2max.modeling.models import MODEL_REGISTRY, PARAM_GRIDS, make_estimator, nested_cv

logger = logging.getLogger(__name__)

# Column names used by the original tuning CSVs
_CSV_COLUMNS = {
    "r2": "r2",
    "rmse": "rmse",
    "mae": "mae",
    "mape": "mape",
    "see_ml": "SEE_ml",
    "see": "SEE",
    "see_ml_pct": "SEE%_ml",
    "see_pct": "SEE%",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ego", type=Path, default=config.DEFAULT_EGO_PATH)
    p.add_argument("--leico", type=Path, default=config.DEFAULT_LEICO_PATH)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3], choices=sorted(config.FEATURE_LEVELS))
    p.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY), choices=sorted(MODEL_REGISTRY))
    p.add_argument("--output-dir", type=Path, default=config.REPORTS_DIR / "tuning")
    p.add_argument("--outer-splits", type=int, default=config.OUTER_CV_SPLITS)
    p.add_argument("--inner-splits", type=int, default=config.INNER_CV_SPLITS)
    p.add_argument("--n-jobs", type=int, default=None, help="Parallel jobs for GridSearchCV")
    p.add_argument("--seed", type=int, default=config.SEED)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = load_dataset(args.ego, args.leico)
    dev, _ = split_by_patient(df, random_state=args.seed)  # the test split is never touched here

    for level in args.levels:
        out_dir = args.output_dir / f"level{level}"
        out_dir.mkdir(parents=True, exist_ok=True)
        X, y = split_xy(dev, level)
        lines = []
        for name in args.models:
            logger.info("Level %d - %s", level, name)
            estimator = make_estimator(name)
            if "random_state" in estimator.get_params():
                estimator.set_params(random_state=args.seed)
            result = nested_cv(
                estimator,
                PARAM_GRIDS[name],
                X,
                y,
                groups=dev[config.ID_COLUMN],
                outer_splits=args.outer_splits,
                inner_splits=args.inner_splits,
                n_jobs=args.n_jobs,
            )
            result.scores.rename(columns=_CSV_COLUMNS).to_csv(out_dir / f"{name}.csv")
            lines.append(f"{name} : {result.most_common_params}, n-times: {result.most_common_count}")
            means = result.scores.mean()
            logger.info("  R2=%.3f  MAE=%.1f  SEE=%.1f", means["r2"], means["mae"], means["see"])
        (out_dir / "parameters.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
