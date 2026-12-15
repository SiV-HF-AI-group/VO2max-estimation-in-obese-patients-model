"""Train the final VO2max model(s) and evaluate them on a held-out, patient-level test split.

Example
-------
    vo2max-train --ego data/raw/EGO_export.csv --leico data/raw/LEICO_export.csv --levels 1 2 3

For each level this writes ``models/vo2max_level{N}.joblib`` and
``reports/metrics_level{N}.csv`` (bootstrap mean and 95% CI for all metrics, overall, by sex
and for a mean-predicting dummy baseline). The CERG non-exercise equation is evaluated on the
same test split (complete cases) and written to ``reports/metrics_cerg.csv``.

NB: saved models contain the training rows (KNNImputer stores them), so model files are
patient data and must stay in the project's secure storage.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor

from vo2max import config
from vo2max.baselines import CERG_COLUMNS, CERGBaseline
from vo2max.dataset import load_dataset, split_by_patient
from vo2max.metrics import bootstrap_all_metrics, summarize_bootstrap
from vo2max.modeling.models import VO2maxModel

logger = logging.getLogger(__name__)

SUBGROUPS = {"all": None, "female": 0, "male": 1}


def evaluate(
    model,
    test: pd.DataFrame,
    features: list[str],
    n_bootstrap: int = config.N_BOOTSTRAP,
    seed: int = config.SEED,
    cluster_column: str | None = None,
) -> pd.DataFrame:
    """Bootstrap-evaluate ``model`` on ``test`` overall and per sex; returns a long table."""
    tables = []
    for name, sex in SUBGROUPS.items():
        subset = test if sex is None else test[test[config.SEX_COLUMN] == sex]
        if len(subset) < 3:
            logger.warning("Skipping subgroup %s: fewer than 3 test rows", name)
            continue
        results = bootstrap_all_metrics(
            subset,
            model,
            n_iterations=n_bootstrap,
            feature_columns=features,
            random_state=seed,
            cluster_column=cluster_column,
        )
        table = summarize_bootstrap(results)
        table.insert(0, "n_rows", len(subset))
        table.insert(0, "subgroup", name)
        tables.append(table.rename_axis("metric").reset_index())
    return pd.concat(tables, ignore_index=True)


def train_level(
    dev: pd.DataFrame,
    test: pd.DataFrame,
    level: int,
    models_dir: Path,
    reports_dir: Path,
    n_bootstrap: int = config.N_BOOTSTRAP,
    seed: int = config.SEED,
    cluster_column: str | None = None,
) -> tuple[Path, pd.DataFrame]:
    """Fit the configured final model for one level, evaluate it and save model + metrics."""
    model = VO2maxModel.from_config(level).fit(dev)
    logger.info("Level %d: fitted %r", level, model)

    kw = {"n_bootstrap": n_bootstrap, "seed": seed, "cluster_column": cluster_column}
    metrics = evaluate(model, test, model.features, **kw)
    metrics.insert(0, "model", model.estimator_name)

    dummy = DummyRegressor(strategy="mean").fit(dev[model.features], dev[config.TARGET])
    dummy_metrics = evaluate(dummy, test, model.features, **kw)
    dummy_metrics.insert(0, "model", "DummyRegressor(mean)")

    table = pd.concat([metrics, dummy_metrics], ignore_index=True)
    table.insert(0, "level", level)

    model.metadata.update(
        n_test_rows=int(len(test)), n_test_patients=int(test[config.ID_COLUMN].nunique()), seed=seed
    )
    model_path = model.save(models_dir / f"vo2max_level{level}.joblib")
    reports_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(reports_dir / f"metrics_level{level}.csv", index=False)
    return model_path, table


def evaluate_cerg(
    test: pd.DataFrame,
    pa: float = 0.0,
    n_bootstrap: int = config.N_BOOTSTRAP,
    seed: int = config.SEED,
    cluster_column: str | None = None,
) -> pd.DataFrame:
    """Evaluate the CERG equation on the complete-case rows of the test split."""
    complete = test.dropna(subset=CERG_COLUMNS)
    logger.info("CERG: %d of %d test rows have complete inputs", len(complete), len(test))
    table = evaluate(
        CERGBaseline(pa=pa),
        complete,
        CERG_COLUMNS,
        n_bootstrap=n_bootstrap,
        seed=seed,
        cluster_column=cluster_column,
    )
    table.insert(0, "model", f"CERG (pa={pa:g}, complete cases)")
    return table


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ego", type=Path, default=config.DEFAULT_EGO_PATH, help="EGO export CSV")
    p.add_argument("--leico", type=Path, default=config.DEFAULT_LEICO_PATH, help="LEICO export CSV")
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3], choices=sorted(config.FEATURE_LEVELS))
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    p.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    p.add_argument("--n-bootstrap", type=int, default=config.N_BOOTSTRAP)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument(
        "--save-splits",
        action="store_true",
        help="Also write the dev/test tables to --processed-dir (contains patient-level data!)",
    )
    p.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DATA_DIR)
    p.add_argument(
        "--cluster-bootstrap",
        action="store_true",
        help="Bootstrap patients instead of visits (default: visits, as in the notebooks)",
    )
    p.add_argument(
        "--cerg-pa",
        type=float,
        default=0.0,
        help="PA-index used for the CERG baseline (default 0 = inactive)",
    )
    p.add_argument("--no-cerg", action="store_true", help="Skip the CERG baseline evaluation")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = load_dataset(args.ego, args.leico)
    dev, test = split_by_patient(df, random_state=args.seed)
    logger.info(
        "Loaded %d visits from %d patients (dev %d / test %d patients)",
        len(df),
        df[config.ID_COLUMN].nunique(),
        dev[config.ID_COLUMN].nunique(),
        test[config.ID_COLUMN].nunique(),
    )
    if args.save_splits:
        args.processed_dir.mkdir(parents=True, exist_ok=True)
        dev.to_csv(args.processed_dir / "dev.csv", index=False)
        test.to_csv(args.processed_dir / "test.csv", index=False)

    cluster = config.ID_COLUMN if args.cluster_bootstrap else None
    summary = {}
    if not args.no_cerg:
        cerg = evaluate_cerg(
            test, pa=args.cerg_pa, n_bootstrap=args.n_bootstrap, seed=args.seed, cluster_column=cluster
        )
        args.reports_dir.mkdir(parents=True, exist_ok=True)
        cerg.to_csv(args.reports_dir / "metrics_cerg.csv", index=False)
        overall = cerg[cerg["subgroup"] == "all"]
        summary["cerg"] = {row.metric: round(row.mean, 4) for row in overall.itertuples()}

    for level in args.levels:
        path, table = train_level(
            dev,
            test,
            level,
            args.models_dir,
            args.reports_dir,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            cluster_column=cluster,
        )
        overall = table[(table["subgroup"] == "all") & (table["model"] != "DummyRegressor(mean)")]
        summary[f"level{level}"] = {
            "model_path": str(path),
            **{row.metric: round(row.mean, 4) for row in overall.itertuples()},
        }
        logger.info("Level %d saved to %s", level, path)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
