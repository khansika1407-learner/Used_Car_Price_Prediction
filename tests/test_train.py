import hashlib
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from src.clean_data import PROJECT_ROOT
from src.preprocessing import fit_preprocessors
from src.train import MODEL_NAMES, regression_metrics, train_models


def listings(start, count):
    return pd.DataFrame(
        [
            {
                "name": f"BMW Model {number % 3}",
                "brand": "BMW",
                "model": f"Model {number % 3}",
                "body": "sedan",
                "year": 2000 + number,
                "selling_price": 5000 + number * 1000,
                "mileage": 100 - number,
                "engine_volume": 2.0,
                "fuel": "Petrol" if number % 2 else "Diesel",
                "registration": "yes",
            }
            for number in range(start, start + count)
        ]
    )


def test_training_compares_two_candidates_and_selects_by_validation_mae():
    training, validation = listings(0, 12), listings(12, 4)
    preprocessors = fit_preprocessors(training)
    before = preprocessors["random_forest"].transform(training).copy()
    pipelines, report, predictions = train_models(training, validation, preprocessors)
    assert set(pipelines) == {*MODEL_NAMES, "median_baseline"}
    assert report["selected_model"] == min(
        MODEL_NAMES, key=lambda name: report["models"][name]["validation"]["mae"]
    )
    expected_median = training["selling_price"].median()
    np.testing.assert_allclose(predictions["median_baseline_prediction"], expected_median)
    for name in pipelines:
        expected = regression_metrics(
            validation["selling_price"], predictions[f"{name}_prediction"]
        )
        assert report["models"][name]["validation"] == expected
    assert not report["test_evaluated"]
    np.testing.assert_allclose(
        before.toarray(), preprocessors["random_forest"].transform(training).toarray()
    )


def test_validation_targets_do_not_change_fitted_models_and_reload_is_exact(tmp_path):
    training, validation = listings(0, 12), listings(12, 4)
    preprocessors = fit_preprocessors(training)
    first, _, _ = train_models(training, validation, preprocessors)
    changed = validation.copy()
    changed["selling_price"] *= 2
    second, _, _ = train_models(training, changed, preprocessors)
    for name in first:
        np.testing.assert_allclose(
            first[name].predict(validation), second[name].predict(validation)
        )
        path = tmp_path / f"{name}.joblib"
        joblib.dump(first[name], path)
        np.testing.assert_allclose(
            joblib.load(path).predict(validation), first[name].predict(validation)
        )


def test_metrics_count_nonpositive_predictions_without_clipping():
    metrics = regression_metrics([100, 200], [-10, 0])
    assert metrics["mae"] == 155
    assert metrics["nonpositive_predictions"] == 2
    with pytest.raises(ValueError, match="finite"):
        regression_metrics([100, 200], [np.nan, 10])


def test_requires_sufficient_rows_and_both_preprocessors():
    training, validation = listings(0, 12), listings(12, 4)
    preprocessors = fit_preprocessors(training)
    with pytest.raises(ValueError, match="at least two"):
        train_models(training, validation.iloc[:1], preprocessors)
    with pytest.raises(ValueError, match="exactly"):
        train_models(training, validation, {})


def test_cli_uses_only_train_and_validation_and_checks_preprocessing_provenance(tmp_path):
    source_dir = tmp_path / "splits"
    source_dir.mkdir()
    training, validation = listings(0, 12), listings(12, 4)
    frames = {"train": training, "validation": validation}
    for name, frame in frames.items():
        frame.to_csv(source_dir / f"{name}.csv", index=False)
    preprocessing_dir = tmp_path / "preprocessing"
    preprocessing_dir.mkdir()
    for name, preprocessor in fit_preprocessors(training).items():
        joblib.dump(preprocessor, preprocessing_dir / f"{name}.joblib")
    fingerprints = {
        name: hashlib.sha256((source_dir / f"{name}.csv").read_bytes()).hexdigest()
        for name in frames
    }
    (preprocessing_dir / "preprocessing_report.json").write_text(
        json.dumps({"fit_split": "train", "source_sha256": fingerprints}),
        encoding="utf-8",
    )
    model_dir, report_dir = tmp_path / "models", tmp_path / "reports"
    command = [
        sys.executable,
        "-m",
        "src.train",
        "--input-dir",
        str(source_dir),
        "--preprocessing-dir",
        str(preprocessing_dir),
        "--model-dir",
        str(model_dir),
        "--report-dir",
        str(report_dir),
    ]
    result = subprocess.run(
        command, cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    )
    assert "Test set not read" in result.stdout
    assert not (source_dir / "test.csv").exists()
    report = json.loads((report_dir / "training_report.json").read_text())
    saved = joblib.load(model_dir / "price_pipeline.joblib")
    predictions = pd.read_csv(report_dir / "validation_predictions.csv")
    np.testing.assert_allclose(
        saved.predict(validation),
        predictions[f"{report['selected_model']}_prediction"],
    )
    assert report["source_sha256"] == fingerprints
    training.iloc[:3].to_csv(source_dir / "train.csv", index=False)
    failed = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert failed.returncode != 0
    assert "does not match these splits" in failed.stderr
