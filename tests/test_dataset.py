"""Tests for vo2max.dataset (reading, wide -> long reshaping, merging, splitting)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import TIME_VARYING, make_wide_cohort, write_export

from vo2max import config
from vo2max.dataset import (
    baseline_values_only,
    load_dataset,
    merge_cohorts,
    prepare_cohort,
    read_cohort_csv,
    split_by_patient,
    structure_follow_up_values,
)

# --------------------------------------------------------------------------------------
# read_cohort_csv / baseline_values_only
# --------------------------------------------------------------------------------------


def test_read_cohort_csv_roundtrip_decimal_comma(tmp_path, wide_leico):
    path = write_export(wide_leico, tmp_path / "leico.csv")
    # Sanity check that the file really uses ';' and decimal commas.
    text = path.read_text()
    assert ";" in text.splitlines()[0]
    assert "," in text.splitlines()[1]

    df = read_cohort_csv(path)
    assert list(df.columns) == list(wide_leico.columns)
    pd.testing.assert_frame_equal(df, wide_leico.astype(float), check_dtype=False)


def test_read_cohort_csv_coerces_non_numeric_to_nan(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("Age;Gender;Height;Waist_B\n40;1;180,5; \n50;0;165;n/a\n")
    df = read_cohort_csv(path)
    assert df["Height"].tolist() == [180.5, 165.0]
    assert df["Waist_B"].isna().all()
    assert all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)


def test_baseline_values_only_keeps_baseline_and_static_columns(wide_ego):
    out = baseline_values_only(wide_ego)
    assert {"Age", "Gender", "Height"} <= set(out.columns)
    assert all(c.endswith("_B") or "_" not in c for c in out.columns)
    assert "Bodyweight_B" in out.columns
    assert "Bodyweight_9" not in out.columns


# --------------------------------------------------------------------------------------
# structure_follow_up_values
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("dataset", "fixture"), [("ego", "wide_ego"), ("leico", "wide_leico")])
def test_reshape_row_count_and_columns(dataset, fixture, request):
    wide = request.getfixturevalue(fixture)
    n_visits = len(config.COHORT_VISIT_SUFFIXES[dataset])
    long = structure_follow_up_values(wide, dataset)

    assert len(long) == len(wide) * n_visits
    assert list(long.columns[: len(config.STATIC_COLUMNS)]) == config.STATIC_COLUMNS
    for var in TIME_VARYING:
        assert var in long.columns
    assert long.index.equals(pd.RangeIndex(len(long)))


def test_reshape_assigns_ids_by_row_order(wide_ego):
    long = structure_follow_up_values(wide_ego, "ego")
    n = len(wide_ego)
    n_visits = len(config.COHORT_VISIT_SUFFIXES["ego"])
    expected_ids = np.tile(np.arange(n), n_visits)
    np.testing.assert_array_equal(long[config.ID_COLUMN].to_numpy(), expected_ids)
    # Each patient appears once per visit
    assert (long[config.ID_COLUMN].value_counts() == n_visits).all()


@pytest.mark.parametrize("dataset", ["ego", "leico"])
def test_reshape_stacks_visits_in_suffix_order(dataset):
    wide = make_wide_cohort(dataset, n_patients=7, seed=3, missing_frac=0.0)
    long = structure_follow_up_values(wide, dataset)
    n = len(wide)
    for i, suffix in enumerate(config.COHORT_VISIT_SUFFIXES[dataset]):
        block = long.iloc[i * n : (i + 1) * n]
        for var in TIME_VARYING:
            np.testing.assert_array_equal(block[var].to_numpy(), wide[var + suffix].to_numpy())
        # Static columns are repeated for every visit
        np.testing.assert_array_equal(block["Age"].to_numpy(), wide["Age"].to_numpy())
        np.testing.assert_array_equal(block["Gender"].to_numpy(), wide["Gender"].to_numpy())


def test_reshape_does_not_mutate_input(wide_ego):
    before = wide_ego.copy()
    structure_follow_up_values(wide_ego, "ego")
    pd.testing.assert_frame_equal(wide_ego, before)
    assert config.ID_COLUMN not in wide_ego.columns


def test_reshape_dataset_name_is_case_insensitive(wide_leico):
    pd.testing.assert_frame_equal(
        structure_follow_up_values(wide_leico, "LEICO"), structure_follow_up_values(wide_leico, "leico")
    )


def test_reshape_unknown_dataset_raises(wide_ego):
    with pytest.raises(ValueError, match="Unknown dataset"):
        structure_follow_up_values(wide_ego, "hunt")


# --------------------------------------------------------------------------------------
# prepare_cohort
# --------------------------------------------------------------------------------------


def test_prepare_ego_converts_l_min_to_ml_min():
    wide = make_wide_cohort("ego", n_patients=10, seed=5, missing_frac=0.0)
    long = prepare_cohort(wide, "ego")
    expected = structure_follow_up_values(wide, "ego")["Vo2_L_min_peak"] * 1000
    np.testing.assert_allclose(long[config.TARGET].to_numpy(), expected.to_numpy())
    # Plausible ml/min range for the synthetic data, not L/min
    assert long[config.TARGET].min() > 100


def test_prepare_leico_keeps_ml_min_unchanged():
    wide = make_wide_cohort("leico", n_patients=10, seed=5, missing_frac=0.0)
    long = prepare_cohort(wide, "leico")
    expected = structure_follow_up_values(wide, "leico")[config.TARGET]
    np.testing.assert_allclose(long[config.TARGET].to_numpy(), expected.to_numpy())


@pytest.mark.parametrize("dataset", ["ego", "leico"])
def test_prepare_drops_visits_without_vo2(dataset):
    wide = make_wide_cohort(dataset, n_patients=10, seed=6, missing_frac=0.0)
    vo2 = "Vo2_L_min_peak" if dataset == "ego" else "Vo2_ml_min"
    suffix = config.COHORT_VISIT_SUFFIXES[dataset][1]
    wide.loc[[0, 3, 4], f"{vo2}{suffix}"] = np.nan

    long = prepare_cohort(wide, dataset)
    n_visits = len(config.COHORT_VISIT_SUFFIXES[dataset])
    assert len(long) == 10 * n_visits - 3
    assert long[config.TARGET].notna().all()
    assert list(long.columns) == config.MODEL_COLUMNS
    assert long.index.equals(pd.RangeIndex(len(long)))


@pytest.mark.parametrize("dataset", ["ego", "leico"])
def test_prepare_drops_patients_without_baseline_vo2(dataset):
    wide = make_wide_cohort(dataset, n_patients=10, seed=7, missing_frac=0.0)
    wide.loc[[2, 5], config.COHORT_BASELINE_VO2_COLUMN[dataset]] = np.nan

    long = prepare_cohort(wide, dataset)
    assert long[config.ID_COLUMN].nunique() == 8
    # IDs are re-assigned 0..n-1 over the kept patients
    assert sorted(long[config.ID_COLUMN].unique()) == list(range(8))
    # Follow-up visits of the dropped patients are gone too
    n_visits = len(config.COHORT_VISIT_SUFFIXES[dataset])
    assert len(long) == 8 * n_visits


def test_prepare_does_not_mutate_input(wide_ego):
    before = wide_ego.copy()
    prepare_cohort(wide_ego, "ego")
    pd.testing.assert_frame_equal(wide_ego, before)


# --------------------------------------------------------------------------------------
# merge_cohorts / load_dataset
# --------------------------------------------------------------------------------------


def test_merge_cohorts_gives_unique_ids(wide_ego, wide_leico):
    ego = prepare_cohort(wide_ego, "ego")
    leico = prepare_cohort(wide_leico, "leico")
    ego_before = ego.copy()

    merged = merge_cohorts(ego, leico)

    assert len(merged) == len(ego) + len(leico)
    assert (
        merged[config.ID_COLUMN].nunique()
        == ego[config.ID_COLUMN].nunique() + leico[config.ID_COLUMN].nunique()
    )
    ego_ids = set(merged[config.ID_COLUMN].iloc[: len(ego)])
    leico_ids = set(merged[config.ID_COLUMN].iloc[len(ego) :])
    assert ego_ids.isdisjoint(leico_ids)
    # EGO rows first, shifted past the largest LEICO ID
    assert min(ego_ids) == leico[config.ID_COLUMN].max() + 1
    assert set(leico_ids) == set(leico[config.ID_COLUMN])
    # Input not mutated
    pd.testing.assert_frame_equal(ego, ego_before)


def test_load_dataset_from_exports(export_paths, wide_ego, wide_leico):
    df = load_dataset(*export_paths)
    assert list(df.columns) == config.MODEL_COLUMNS
    assert df[config.TARGET].notna().all()
    assert df[config.ID_COLUMN].nunique() == len(wide_ego) + len(wide_leico)
    # VO2 is in ml/min for both cohorts
    assert df[config.TARGET].min() > 100


# --------------------------------------------------------------------------------------
# split_by_patient
# --------------------------------------------------------------------------------------


def test_split_by_patient_has_no_overlap(long_df):
    dev, test = split_by_patient(long_df)
    dev_ids = set(dev[config.ID_COLUMN])
    test_ids = set(test[config.ID_COLUMN])
    assert dev_ids.isdisjoint(test_ids)
    assert dev_ids | test_ids == set(long_df[config.ID_COLUMN])
    assert len(dev) + len(test) == len(long_df)
    n_ids = long_df[config.ID_COLUMN].nunique()
    assert len(test_ids) == int(np.ceil(n_ids * config.TEST_SIZE))


def test_split_by_patient_is_deterministic(long_df):
    dev1, test1 = split_by_patient(long_df, random_state=123)
    dev2, test2 = split_by_patient(long_df, random_state=123)
    pd.testing.assert_frame_equal(dev1, dev2)
    pd.testing.assert_frame_equal(test1, test2)

    _, test3 = split_by_patient(long_df, random_state=124)
    assert set(test3[config.ID_COLUMN]) != set(test1[config.ID_COLUMN])
