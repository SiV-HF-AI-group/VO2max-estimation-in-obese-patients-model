"""Shared fixtures. All data here is synthetic: no real patient data is used in tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vo2max import config

TIME_VARYING = ["Bodyweight", "Waist", "Hip", "BP_sys", "BP_dia", "HR_rest", "HR_max", "FM_kg"]


def make_wide_cohort(dataset: str, n_patients: int = 40, seed: int = 0, missing_frac: float = 0.05):
    """Synthetic wide-format export mimicking the EGO / LEICO column layout.

    VO2 is a noisy linear function of the covariates so that models can learn something.
    """
    rng = np.random.default_rng(seed)
    suffixes = config.COHORT_VISIT_SUFFIXES[dataset]
    vo2_name = "Vo2_L_min_peak" if dataset == "ego" else "Vo2_ml_min"

    df = pd.DataFrame(
        {
            "Age": rng.integers(20, 70, n_patients),
            "Gender": rng.integers(0, 2, n_patients),
            "Height": rng.normal(172, 9, n_patients).round(1),
        }
    )
    for s in suffixes:
        weight = rng.normal(115, 15, n_patients).round(1)
        df[f"Bodyweight{s}"] = weight
        df[f"Waist{s}"] = rng.normal(120, 12, n_patients).round(1)
        df[f"Hip{s}"] = rng.normal(125, 10, n_patients).round(1)
        df[f"BP_sys{s}"] = rng.normal(135, 15, n_patients).round()
        df[f"BP_dia{s}"] = rng.normal(85, 10, n_patients).round()
        df[f"HR_rest{s}"] = rng.normal(70, 10, n_patients).round()
        df[f"HR_max{s}"] = rng.normal(170, 12, n_patients).round()
        df[f"FM_kg{s}"] = rng.normal(50, 10, n_patients).round(1)
        vo2_ml = 500 + 15 * weight + 600 * df["Gender"] - 12 * df["Age"] + rng.normal(0, 150, n_patients)
        df[f"{vo2_name}{s}"] = (vo2_ml / 1000).round(3) if dataset == "ego" else vo2_ml.round()

    # Sprinkle missing follow-up values (never at baseline VO2, so every patient is kept)
    for col in df.columns:
        if col.endswith("_B") or "_" not in col:
            continue
        df.loc[rng.random(n_patients) < missing_frac, col] = np.nan
    return df


def write_export(df: pd.DataFrame, path):
    """Write like the real exports: ';' separator and decimal comma."""
    df.to_csv(path, sep=config.CSV_SEPARATOR, decimal=config.CSV_DECIMAL, index=False)
    return path


@pytest.fixture
def wide_ego():
    return make_wide_cohort("ego", n_patients=40, seed=1)


@pytest.fixture
def wide_leico():
    return make_wide_cohort("leico", n_patients=40, seed=2)


@pytest.fixture
def export_paths(tmp_path, wide_ego, wide_leico):
    ego = write_export(wide_ego, tmp_path / "EGO_export.csv")
    leico = write_export(wide_leico, tmp_path / "LEICO_export.csv")
    return ego, leico


@pytest.fixture
def long_df(export_paths):
    from vo2max.dataset import load_dataset

    return load_dataset(*export_paths)
