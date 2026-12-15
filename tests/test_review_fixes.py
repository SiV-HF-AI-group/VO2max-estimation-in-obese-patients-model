"""Regression tests for issues found in code review (all data synthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vo2max.baselines import CERGBaseline, cerg_vo2max_relative
from vo2max.dataset import coerce_numeric, read_cohort_csv
from vo2max.metrics import bootstrap_all_metrics, regression_metrics
from vo2max.modeling.models import VO2maxModel


def test_blank_cell_does_not_wipe_decimal_comma_column(tmp_path):
    path = tmp_path / "export.csv"
    path.write_text("Age;Height;Waist_B\n40;180,5;101,2\n50; ;99,0\n60;170,0;\n", encoding="latin-1")
    df = read_cohort_csv(path)
    assert df["Height"].tolist()[0] == pytest.approx(180.5)
    assert np.isnan(df["Height"].iloc[1])
    assert df["Height"].iloc[2] == pytest.approx(170.0)
    assert df["Waist_B"].iloc[:2].tolist() == pytest.approx([101.2, 99.0])


def test_bom_is_stripped_from_first_header(tmp_path):
    path = tmp_path / "export.csv"
    path.write_bytes("\ufeffAge;Height\n40;180,5\n".encode("utf-8"))
    df = read_cohort_csv(path)
    assert list(df.columns) == ["Age", "Height"]


def test_coerce_numeric_logs_lost_values(caplog):
    df = pd.DataFrame({"x": ["1,5", "abc", None]})
    with caplog.at_level("WARNING"):
        out = coerce_numeric(df)
    assert out["x"].iloc[0] == pytest.approx(1.5)
    assert out["x"].iloc[1:].isna().all()
    assert "non-numeric" in caplog.text


def test_per_kg_see_ignores_rows_with_missing_bodyweight():
    y = np.array([2000.0, 2500, 3000, 3500, 2800])
    pred = y + np.array([100.0, -50, 20, -80, 60])
    bw = np.array([100.0, np.nan, 110, 120, 105])
    m = regression_metrics(y, pred, bw)
    assert np.isfinite(m["see_ml"]) and np.isfinite(m["see_ml_pct"])
    keep = np.isfinite(bw)
    expected = regression_metrics(y[keep], pred[keep], bw[keep])["see_ml"]
    assert m["see_ml"] == pytest.approx(expected)


def test_cluster_bootstrap_keeps_whole_patients(long_df):
    class Recorder:
        def __init__(self):
            self.ids = []

        def predict(self, X):
            return np.full(len(X), 2500.0)

    data = long_df.dropna(subset=["Bodyweight"]).reset_index(drop=True)
    visits_per_id = data.groupby("ID").size()
    res = bootstrap_all_metrics(
        data, Recorder(), n_iterations=5, feature_columns=["Age"], cluster_column="ID"
    )
    assert all(len(v) == 5 for v in res.values())
    # reproducible
    res2 = bootstrap_all_metrics(
        data, Recorder(), n_iterations=5, feature_columns=["Age"], cluster_column="ID"
    )
    np.testing.assert_allclose(res["mae"], res2["mae"])
    assert visits_per_id.max() > 1


def test_cerg_pa_array_and_misaligned_series():
    df = pd.DataFrame(
        {"Gender": [0, 1], "Age": [40, 50], "Waist": [100.0, 110.0], "HR_rest": [70, 65]}, index=[10, 11]
    )
    by_array = cerg_vo2max_relative(df, pa=np.array([5.0, 10.0]))
    assert by_array.loc[10] == pytest.approx(74.736 - 0.247 * 40 - 0.259 * 100 - 0.114 * 70 + 0.198 * 5)
    assert by_array.loc[11] == pytest.approx(100.27 - 0.296 * 50 - 0.369 * 110 - 0.155 * 65 + 0.226 * 10)
    with pytest.raises(ValueError):
        cerg_vo2max_relative(df, pa=pd.Series([1.0, 2.0]))  # index 0,1 != 10,11
    with pytest.raises(ValueError):
        cerg_vo2max_relative(df, pa=np.array([1.0, 2.0, 3.0]))


def test_cerg_baseline_predict_absolute():
    df = pd.DataFrame({"Gender": [1], "Age": [50], "Waist": [110.0], "HR_rest": [65], "Bodyweight": [120.0]})
    rel = 100.27 - 0.296 * 50 - 0.369 * 110 - 0.155 * 65
    assert CERGBaseline().predict(df)[0] == pytest.approx(rel * 120)


def test_train_cli_writes_cerg_report_and_supports_cluster_bootstrap(export_paths, tmp_path):
    from vo2max.modeling import train

    ego, leico = export_paths
    rc = train.main(
        [
            "--ego", str(ego), "--leico", str(leico), "--levels", "1",
            "--models-dir", str(tmp_path / "m"), "--reports-dir", str(tmp_path / "r"),
            "--n-bootstrap", "10", "--cluster-bootstrap",
        ]
    )  # fmt: skip
    assert rc == 0
    cerg = pd.read_csv(tmp_path / "r" / "metrics_cerg.csv")
    assert {"model", "subgroup", "n_rows", "metric", "mean"} <= set(cerg.columns)
    assert cerg["model"].str.startswith("CERG").all()
    assert VO2maxModel.load(tmp_path / "m" / "vo2max_level1.joblib").level == 1
