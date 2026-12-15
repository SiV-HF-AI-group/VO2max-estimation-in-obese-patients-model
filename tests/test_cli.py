"""End-to-end tests of the train / tune / predict command-line entry points.

Everything is written below ``tmp_path``; the repository's models/, reports/ and data/
directories are never touched.
"""

from __future__ import annotations

import contextlib
import io
import json

import pandas as pd
import pytest
from conftest import make_wide_cohort, write_export

from vo2max import config
from vo2max.dataset import load_dataset, split_by_patient
from vo2max.modeling import predict, train, tune
from vo2max.modeling.models import VO2maxModel

N_BOOT = 20


@pytest.fixture(scope="module")
def module_exports(tmp_path_factory):
    """Synthetic exports with complete Bodyweight.

    Per-kg metrics are NaN for any evaluated row without Bodyweight (see test_metrics), so
    Bodyweight is made complete here to check every reported metric end to end.
    """
    d = tmp_path_factory.mktemp("exports")
    paths = []
    for name, seed in [("ego", 1), ("leico", 2)]:
        wide = make_wide_cohort(name, n_patients=40, seed=seed)
        bw_cols = [c for c in wide.columns if c.startswith(config.BODYWEIGHT)]
        wide[bw_cols] = wide[bw_cols].fillna(115.0)
        paths.append(write_export(wide, d / f"{name.upper()}_export.csv"))
    return tuple(paths)


@pytest.fixture(scope="module")
def trained(module_exports, tmp_path_factory):
    """Run ``vo2max-train`` once for all levels; return (models_dir, reports_dir, summary)."""
    ego, leico = module_exports
    root = tmp_path_factory.mktemp("train")
    models_dir, reports_dir = root / "models", root / "reports"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = train.main(
            [
                "--ego", str(ego),
                "--leico", str(leico),
                "--levels", "1", "2", "3",
                "--models-dir", str(models_dir),
                "--reports-dir", str(reports_dir),
                "--n-bootstrap", str(N_BOOT),
            ]
        )  # fmt: skip
    assert rc == 0
    summary = json.loads(buf.getvalue())
    return models_dir, reports_dir, summary


def test_train_writes_models_reports_and_summary(trained):
    models_dir, reports_dir, summary = trained
    assert set(summary) == {"cerg", "level1", "level2", "level3"}
    for level in (1, 2, 3):
        model_path = models_dir / f"vo2max_level{level}.joblib"
        assert model_path.exists()
        model = VO2maxModel.load(model_path)
        assert model.level == level
        assert model.estimator_name == config.FINAL_MODELS[level]["estimator"]
        assert model.metadata["seed"] == config.SEED
        assert model.metadata["n_test_patients"] > 0

        entry = summary[f"level{level}"]
        assert entry["model_path"] == str(model_path)
        assert {"r2", "mae", "see", "see_ml"} <= set(entry)

        table = pd.read_csv(reports_dir / f"metrics_level{level}.csv")
        assert list(table.columns) == [
            "level", "model", "metric", "subgroup", "n_rows", "mean", "lower_95", "upper_95",
        ]  # fmt: skip
        assert set(table["model"]) == {model.estimator_name, "DummyRegressor(mean)"}
        assert set(table["subgroup"]) == {"all", "female", "male"}
        # 8 metrics x 3 subgroups x 2 models
        assert len(table) == 8 * 3 * 2
        assert (table["lower_95"] <= table["mean"] + 1e-9).all()
        assert (table["mean"] <= table["upper_95"] + 1e-9).all()


def test_train_test_split_matches_library(trained, module_exports):
    """The model metadata reflects the patient-level split used by the library."""
    models_dir, _, _ = trained
    df = load_dataset(*module_exports)
    dev, test = split_by_patient(df)
    model = VO2maxModel.load(models_dir / "vo2max_level1.joblib")
    assert model.metadata["n_train_rows"] == len(dev)
    assert model.metadata["n_test_rows"] == len(test)
    assert model.metadata["n_test_patients"] == test[config.ID_COLUMN].nunique()


def _new_patients(n: int = 6) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age": [25, 40, 55, 33, 61, 47][:n],
            "Gender": [0, 1, 0, 1, 1, 0][:n],
            "Height": [165.0, 180.0, 170.0, 185.0, 175.0, 160.0][:n],
            "Bodyweight": [110.0, 130.0, 95.0, 140.0, 120.0, 105.0][:n],
        }
    )


def test_predict_cli_to_file(trained, tmp_path):
    models_dir, _, _ = trained
    inp = tmp_path / "new.csv"
    _new_patients().to_csv(inp, index=False)
    out = tmp_path / "out" / "preds.csv"

    rc = predict.main(
        ["--model", str(models_dir / "vo2max_level1.joblib"), "--input", str(inp), "--output", str(out)]
    )
    assert rc == 0
    res = pd.read_csv(out)
    assert len(res) == 6
    for col in [
        "VO2max_pred_ml_min",
        "VO2max_std_ml_min",
        "VO2max_lower95_ml_min",
        "VO2max_upper95_ml_min",
        "VO2max_pred_ml_kg_min",
    ]:
        assert col in res.columns
        assert res[col].notna().all()

    # The CLI gives the same predictions as the loaded model
    model = VO2maxModel.load(models_dir / "vo2max_level1.joblib")
    pd.testing.assert_series_equal(
        res["VO2max_pred_ml_min"],
        pd.Series(model.predict(_new_patients()), name="VO2max_pred_ml_min"),
        check_exact=False,
    )


def test_predict_cli_stdout_no_std_and_custom_format(trained, tmp_path, capsys):
    models_dir, _, _ = trained
    inp = tmp_path / "new_semicolon.csv"
    _new_patients(3).to_csv(inp, index=False, sep=";", decimal=",")

    rc = predict.main(
        [
            "--model", str(models_dir / "vo2max_level1.joblib"),
            "--input", str(inp),
            "--sep", ";",
            "--decimal", ",",
            "--no-std",
        ]
    )  # fmt: skip
    assert rc == 0
    res = pd.read_csv(io.StringIO(capsys.readouterr().out))
    assert len(res) == 3
    assert "VO2max_pred_ml_min" in res.columns
    assert "VO2max_std_ml_min" not in res.columns
    assert res["Height"].tolist() == [165.0, 180.0, 170.0]


def test_predict_cli_missing_feature_errors(trained, tmp_path):
    models_dir, _, _ = trained
    inp = tmp_path / "bad.csv"
    _new_patients().drop(columns=["Bodyweight"]).to_csv(inp, index=False)
    with pytest.raises(KeyError, match="Bodyweight"):
        predict.main(["--model", str(models_dir / "vo2max_level1.joblib"), "--input", str(inp)])


def test_train_save_splits_goes_to_processed_dir(export_paths, tmp_path, monkeypatch, capsys):
    processed = tmp_path / "processed"
    monkeypatch.setattr(config, "PROCESSED_DATA_DIR", processed)
    ego, leico = export_paths
    rc = train.main(
        [
            "--ego", str(ego),
            "--leico", str(leico),
            "--levels", "1",
            "--models-dir", str(tmp_path / "m"),
            "--reports-dir", str(tmp_path / "r"),
            "--n-bootstrap", "5",
            "--save-splits",
        ]
    )  # fmt: skip
    assert rc == 0
    capsys.readouterr()
    dev = pd.read_csv(processed / "dev.csv")
    test = pd.read_csv(processed / "test.csv")
    assert set(dev[config.ID_COLUMN]).isdisjoint(test[config.ID_COLUMN])


def test_train_rejects_unknown_level():
    with pytest.raises(SystemExit):
        train.main(["--levels", "4"])


def test_tune_cli(module_exports, tmp_path, monkeypatch):
    # Keep the search tiny: the full ARD grid has 729 combinations.
    small_grid = {
        "imputer__n_neighbors": [3],
        "Regression__max_iter": [150],
        "Regression__alpha_1": [1e-6, 1e-4],
    }
    monkeypatch.setitem(tune.PARAM_GRIDS, "ARDRegression", small_grid)
    ego, leico = module_exports
    out_dir = tmp_path / "tuning"

    rc = tune.main(
        [
            "--ego", str(ego),
            "--leico", str(leico),
            "--levels", "1",
            "--models", "ARDRegression",
            "--outer-splits", "3",
            "--inner-splits", "2",
            "--output-dir", str(out_dir),
        ]
    )  # fmt: skip
    assert rc == 0

    scores = pd.read_csv(out_dir / "level1" / "ARDRegression.csv", index_col=0)
    assert len(scores) == 3
    assert list(scores.columns) == ["r2", "rmse", "mae", "mape", "SEE", "SEE_ml", "SEE%", "SEE%_ml"]
    assert scores.notna().all().all()

    params_txt = (out_dir / "level1" / "parameters.txt").read_text(encoding="utf-8")
    assert params_txt.startswith("ARDRegression : {")
    assert "n-times:" in params_txt
    assert "Regression__alpha_1" in params_txt
