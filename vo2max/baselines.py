"""Clinical non-exercise baseline: the CERG / HUNT VO2peak prediction equation.

Reference
---------
Nes BM, Janszky I, Vatten LJ, Nilsen TIL, Aspenes ST, Wisløff U. Estimating VO2peak from a
nonexercise prediction model: the HUNT Study, Norway. *Med Sci Sports Exerc*.
2011;43(11):2024-2030. doi:10.1249/MSS.0b013e31821d3f6f (Table 3).

    Men:   100.27  - 0.296*age - 0.369*WC - 0.155*RHR + 0.226*PA-index
    Women:  74.736 - 0.247*age - 0.259*WC - 0.114*RHR + 0.198*PA-index

The women's intercept is 74.736 in Table 3 and is rounded to 74.74 in the paper's text and in
the original notebooks (difference 0.004 ml/kg/min). This module uses the Table 3 value.

Output is VO2peak in ml/kg/min; age in years, waist circumference (WC) in cm, resting heart
rate (RHR) in beats/min. The PA-index is the paper's new leisure-time physical-activity
index (Table 4). An index of 0 means "inactive" (no exercise, or exercise at "take it easy"
intensity), so the notebooks' default ``pa=0`` treats every patient as inactive.

Sex coding in this project: ``Gender`` 0 = female, 1 = male.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CERG_COEFFICIENTS = {
    # sex: (intercept, age, waist, resting HR, physical-activity index)
    0: (74.736, -0.247, -0.259, -0.114, 0.198),  # women
    1: (100.27, -0.296, -0.369, -0.155, 0.226),  # men
}


def cerg_vo2max_relative(df: pd.DataFrame, pa: float | str | pd.Series = 0.0) -> pd.Series:
    """CERG estimate of relative VO2peak (ml/kg/min) for each row of ``df``.

    Parameters
    ----------
    df:
        Needs ``Gender``, ``Age``, ``Waist`` and ``HR_rest``.
    pa:
        PA-index: a scalar applied to everyone, the name of a column in ``df``, a Series
        matched to ``df`` by index label, or an array of length ``len(df)``. Defaults to 0 (inactive),
        as in the original notebooks. Fix it a priori; do not tune it on test data.

    Rows with a sex code other than 0/1 or with missing inputs give ``NaN``.
    """
    if isinstance(pa, str):
        pa_values = df[pa].astype(float)
    elif isinstance(pa, pd.Series):
        if not df.index.isin(pa.index).all():
            raise ValueError("`pa` Series is missing index labels of `df` (use .to_numpy() for positional).")
        pa_values = pa.reindex(df.index).astype(float)
    elif np.ndim(pa) == 0:
        pa_values = pd.Series(float(pa), index=df.index)
    else:
        arr = np.asarray(pa, dtype=float)
        if arr.shape != (len(df),):
            raise ValueError(f"`pa` array has shape {arr.shape}; expected ({len(df)},).")
        pa_values = pd.Series(arr, index=df.index)

    out = pd.Series(np.nan, index=df.index, dtype=float)
    for sex, (b0, b_age, b_waist, b_hr, b_pa) in CERG_COEFFICIENTS.items():
        mask = df["Gender"] == sex
        sub = df.loc[mask]
        out.loc[mask] = (
            b0
            + b_age * sub["Age"].astype(float)
            + b_waist * sub["Waist"].astype(float)
            + b_hr * sub["HR_rest"].astype(float)
            + b_pa * pa_values.loc[mask]
        )
    return out


def cerg_vo2max_absolute(df: pd.DataFrame, pa: float | str | pd.Series = 0.0) -> pd.Series:
    """CERG estimate of absolute VO2peak (ml/min): relative estimate × ``Bodyweight``."""
    return cerg_vo2max_relative(df, pa=pa) * df["Bodyweight"]


#: Columns the CERG equation needs (plus Bodyweight to convert to ml/min).
CERG_COLUMNS = ["Age", "Gender", "Waist", "HR_rest", "Bodyweight"]


class CERGBaseline:
    """Adapter with a scikit-learn-like ``predict`` so CERG can be scored like the ML models.

    Predicts absolute VO2peak (ml/min). Rows with missing inputs give ``NaN``; evaluate it on
    complete cases only.
    """

    def __init__(self, pa: float = 0.0) -> None:
        self.pa = pa

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return cerg_vo2max_absolute(X, pa=self.pa).to_numpy()
