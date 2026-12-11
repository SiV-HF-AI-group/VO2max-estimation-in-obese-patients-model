"""Tests for the CERG / HUNT non-exercise VO2peak equation (Nes et al. 2011, MSSE 43(11):2024-30).

Expected values are computed by hand from the published sex-specific equations:

    Men:   100.27  - 0.296*age - 0.369*WC - 0.155*RHR + 0.226*PA-index
    Women:  74.736 - 0.247*age - 0.259*WC - 0.114*RHR + 0.198*PA-index
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vo2max.baselines import CERG_COEFFICIENTS, cerg_vo2max_absolute, cerg_vo2max_relative

# Man: 40 y, WC 100 cm, RHR 60 bpm  -> 100.27 - 11.84 - 36.9 - 9.3 = 42.23
MAN_PA0 = 42.23
# Woman: 50 y, WC 90 cm, RHR 70 bpm -> 74.736 - 12.35 - 23.31 - 7.98 = 31.096
WOMAN_PA0 = 31.096
# PA-index 20: man +0.226*20 = +4.52, woman +0.198*20 = +3.96
MAN_PA20 = 46.75
WOMAN_PA20 = 35.056


@pytest.fixture
def people():
    return pd.DataFrame(
        {
            "Gender": [1, 0],
            "Age": [40, 50],
            "Waist": [100.0, 90.0],
            "HR_rest": [60, 70],
            "Bodyweight": [120.0, 100.0],
        },
        index=[10, 20],
    )


def test_coefficients_match_nes_2011():
    assert CERG_COEFFICIENTS[1] == (100.27, -0.296, -0.369, -0.155, 0.226)
    assert CERG_COEFFICIENTS[0] == (74.736, -0.247, -0.259, -0.114, 0.198)
    assert set(CERG_COEFFICIENTS) == {0, 1}  # 0 = female, 1 = male


def test_relative_hand_computed_default_pa(people):
    out = cerg_vo2max_relative(people)
    assert out.index.equals(people.index)
    np.testing.assert_allclose(out.to_numpy(), [MAN_PA0, WOMAN_PA0])


def test_relative_pa_scalar(people):
    out = cerg_vo2max_relative(people, pa=20)
    np.testing.assert_allclose(out.to_numpy(), [MAN_PA20, WOMAN_PA20])


def test_relative_pa_column(people):
    df = people.assign(pa_index=[20, 0])
    out = cerg_vo2max_relative(df, pa="pa_index")
    np.testing.assert_allclose(out.to_numpy(), [MAN_PA20, WOMAN_PA0])


def test_relative_pa_series_is_aligned_by_index(people):
    # Series given in reverse order: must be matched by index label, not position
    pa = pd.Series([20.0, 0.0], index=[20, 10])
    out = cerg_vo2max_relative(people, pa=pa)
    np.testing.assert_allclose(out.to_numpy(), [MAN_PA0, WOMAN_PA20])


def test_relative_unknown_sex_or_missing_input_is_nan():
    df = pd.DataFrame(
        {
            "Gender": [2, np.nan, 1, 0],
            "Age": [40, 40, 40, 50],
            "Waist": [100.0, 100.0, np.nan, 90.0],
            "HR_rest": [60, 60, 60, 70],
        }
    )
    out = cerg_vo2max_relative(df)
    assert out.iloc[:3].isna().all()
    assert out.iloc[3] == pytest.approx(WOMAN_PA0)


def test_float_sex_codes_are_accepted(people):
    out = cerg_vo2max_relative(people.astype({"Gender": float}))
    np.testing.assert_allclose(out.to_numpy(), [MAN_PA0, WOMAN_PA0])


def test_absolute_is_relative_times_bodyweight(people):
    rel = cerg_vo2max_relative(people, pa=20)
    absolute = cerg_vo2max_absolute(people, pa=20)
    pd.testing.assert_series_equal(absolute, rel * people["Bodyweight"], check_names=False)
    np.testing.assert_allclose(absolute.to_numpy(), [MAN_PA20 * 120.0, WOMAN_PA20 * 100.0])


def test_does_not_mutate_input(people):
    before = people.copy()
    cerg_vo2max_absolute(people, pa=5)
    pd.testing.assert_frame_equal(people, before)
