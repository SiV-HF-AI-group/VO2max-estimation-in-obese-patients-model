"""Run a trained VO2max model on new data (inference).

The input is a long-format CSV with one row per patient/visit and the columns of the
model's feature level (``Age``, ``Gender`` [0 = female, 1 = male], ``Height`` [cm],
``Bodyweight`` [kg], ...). Missing values are imputed by the model's KNN imputer.

Example
-------
    vo2max-predict --model models/vo2max_level1.joblib --input new_patients.csv --output predictions.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from vo2max import config
from vo2max.dataset import coerce_numeric
from vo2max.modeling.models import VO2maxModel

logger = logging.getLogger(__name__)


def predict_frame(model: VO2maxModel, df: pd.DataFrame, with_std: bool = True) -> pd.DataFrame:
    """Return ``df`` with added prediction columns.

    Adds ``VO2max_pred_ml_min`` and ``VO2max_pred_ml_kg_min``; for Bayesian models (and when
    ``with_std``) also ``VO2max_std_ml_min`` and a ±1.96·σ interval.
    """
    out = df.copy()
    if with_std and model.supports_std:
        mean, std = model.predict(df, return_std=True)
        out["VO2max_pred_ml_min"] = mean
        out["VO2max_std_ml_min"] = std
        out["VO2max_lower95_ml_min"] = mean - 1.96 * std
        out["VO2max_upper95_ml_min"] = mean + 1.96 * std
    else:
        out["VO2max_pred_ml_min"] = model.predict(df)
    out["VO2max_pred_ml_kg_min"] = out["VO2max_pred_ml_min"] / df[config.BODYWEIGHT]
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="Path to a saved .joblib model")
    p.add_argument("--input", type=Path, required=True, help="CSV with one row per patient visit")
    p.add_argument("--output", type=Path, default=None, help="Output CSV (default: stdout)")
    p.add_argument("--sep", default=",", help="Input CSV field separator (default ',')")
    p.add_argument("--decimal", default=".", help="Input CSV decimal mark (default '.')")
    p.add_argument("--no-std", action="store_true", help="Do not output predictive uncertainty")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    model = VO2maxModel.load(args.model)
    logger.info("Loaded %r", model)
    df = pd.read_csv(args.input, sep=args.sep, decimal=args.decimal, skipinitialspace=True)
    df[[c for c in model.features if c in df.columns]] = coerce_numeric(
        df[[c for c in model.features if c in df.columns]], decimal=args.decimal
    )
    result = predict_frame(model, df, with_std=not args.no_std)

    if args.output is None:
        result.to_csv(sys.stdout, index=False)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        logger.info("Wrote %d predictions to %s", len(result), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
