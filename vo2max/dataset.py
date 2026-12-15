"""Loading and reshaping the EGO and LEICO cohort exports.

The raw exports are *wide*: one row per patient, with one column per variable and visit
(e.g. ``Bodyweight_B``, ``Bodyweight_9``, ...). The functions here turn them into a *long*
table with one row per patient visit, harmonise units and merge the cohorts.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from vo2max import config

logger = logging.getLogger(__name__)


def read_cohort_csv(
    path: str | Path,
    sep: str = config.CSV_SEPARATOR,
    decimal: str = config.CSV_DECIMAL,
    encoding: str = config.CSV_ENCODING,
) -> pd.DataFrame:
    """Read a raw cohort export (``;``-separated, decimal comma) and coerce all columns to numbers.

    Blank cells become ``NaN``. See :func:`coerce_numeric` for how text cells are handled.
    """
    df = pd.read_csv(
        path,
        sep=sep,
        encoding=encoding,
        decimal=decimal,
        skipinitialspace=True,
        na_values=[" ", ""],
    )
    df.columns = [_clean_column_name(c) for c in df.columns]
    return coerce_numeric(df, decimal=decimal)


def _clean_column_name(name: str) -> str:
    """Strip whitespace and a UTF-8 byte-order mark (raw or mis-decoded) from a header."""
    return str(name).replace("﻿", "").replace("ï»¿", "").strip()


def _normalise_number_text(value: object, decimal: str) -> object:
    """Strip a text cell and turn its decimal mark into ``.``; blank or missing gives ``NaN``."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if decimal != ".":
        text = text.replace(decimal, ".")
    return text if text and text.lower() != "nan" else np.nan


def coerce_numeric(df: pd.DataFrame, decimal: str = config.CSV_DECIMAL) -> pd.DataFrame:
    """Convert every column to numbers.

    Text columns are stripped and their decimal mark is normalised before conversion, so a
    single stray text cell does not turn a whole decimal-comma column into ``NaN``. Values
    that still cannot be parsed become ``NaN``, and a warning names the affected columns.
    """
    out = df.copy()
    for col in out.columns:
        series = out[col]
        # pandas < 3 stores text as ``object``; pandas >= 3 uses the ``str`` dtype.
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            series = series.astype(object).map(lambda v: _normalise_number_text(v, decimal))
        converted = pd.to_numeric(series, errors="coerce")
        n_lost = int(converted.isna().sum() - out[col].isna().sum())
        if n_lost > 0:
            logger.warning("Column %r: %d non-numeric value(s) set to NaN", col, n_lost)
        out[col] = converted
    return out


def baseline_values_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep baseline (``*_B``) columns plus the time-invariant columns without an underscore."""
    mask = df.columns.str.endswith("_B") | ~df.columns.str.contains("_")
    return df.loc[:, mask]


def structure_follow_up_values(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Reshape a wide cohort export into long format (one row per patient visit).

    Parameters
    ----------
    df:
        Wide export with ``Age``, ``Gender``, ``Height`` and ``<variable><suffix>`` columns.
    dataset:
        ``"ego"`` or ``"leico"``; selects the visit suffixes in
        :data:`vo2max.config.COHORT_VISIT_SUFFIXES`.

    Returns
    -------
    pandas.DataFrame
        Long table with ``ID`` (0..n-1 by input row order), the static columns and one
        column per time-varying variable, visits stacked in suffix order. The input frame
        is not modified.
    """
    dataset = dataset.lower()
    if dataset not in config.COHORT_VISIT_SUFFIXES:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of {sorted(config.COHORT_VISIT_SUFFIXES)}"
        )
    endings = config.COHORT_VISIT_SUFFIXES[dataset]

    df = df.copy()
    df[config.ID_COLUMN] = np.arange(df.shape[0])
    variables = [c[:-2] for c in df.columns[df.columns.str.endswith("_B")]]

    frames = []
    for ending in endings:
        visit = df[config.STATIC_COLUMNS + [v + ending for v in variables]]
        frames.append(visit.set_axis(config.STATIC_COLUMNS + variables, axis=1))
    return pd.concat(frames, axis=0).reset_index(drop=True)


def prepare_cohort(raw: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Turn one raw cohort export into the long modelling table for that cohort.

    Drops patients without a baseline VO2 test, reshapes to long format, keeps
    :data:`vo2max.config.MODEL_COLUMNS`, drops visits without VO2 and expresses VO2 in ml/min.
    """
    dataset = dataset.lower()
    raw = raw.dropna(subset=[config.COHORT_BASELINE_VO2_COLUMN[dataset]])
    long = structure_follow_up_values(raw, dataset)

    if dataset == "ego":
        # EGO reports peak VO2 in L/min
        long = long.dropna(subset=["Vo2_L_min_peak"]).copy()
        long[config.TARGET] = long["Vo2_L_min_peak"].astype(float) * 1000
    else:
        long = long.dropna(subset=[config.TARGET]).copy()

    return long[config.MODEL_COLUMNS].reset_index(drop=True)


def merge_cohorts(ego: pd.DataFrame, leico: pd.DataFrame) -> pd.DataFrame:
    """Concatenate prepared EGO and LEICO tables, keeping patient IDs unique.

    EGO IDs are shifted past the largest LEICO ID. EGO rows come first, which fixes the
    order of ``ID.unique()`` and therefore the patient-level train/test split.
    """
    ego = ego.copy()
    ego[config.ID_COLUMN] = ego[config.ID_COLUMN] + leico[config.ID_COLUMN].max() + 1
    return pd.concat([ego, leico], axis=0).reset_index(drop=True)


def load_dataset(
    ego_path: str | Path = config.DEFAULT_EGO_PATH,
    leico_path: str | Path = config.DEFAULT_LEICO_PATH,
) -> pd.DataFrame:
    """Load, reshape and merge both cohorts into one long modelling table."""
    ego = prepare_cohort(read_cohort_csv(ego_path), "ego")
    leico = prepare_cohort(read_cohort_csv(leico_path), "leico")
    return merge_cohorts(ego, leico)


def split_by_patient(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into development and test sets so that all visits of a patient stay together."""
    ids = df[config.ID_COLUMN].unique()
    dev_ids, test_ids = train_test_split(ids, test_size=test_size, random_state=random_state)
    dev = df[df[config.ID_COLUMN].isin(dev_ids)]
    test = df[df[config.ID_COLUMN].isin(test_ids)]
    return dev, test
