import hashlib
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from src.clean_data import PROJECT_ROOT, clean_data
from src.dataset_schema import DATASET
from src.evaluate import evaluate_model
from src.explore_data import analyze_data
from src.preprocessing import fit_preprocessors
from src.split_data import split_data
from src.train import train_models


def raw_car(**changes):
    return {
        "Brand": "BMW",
        "Price": "12000",
        "Body": "sedan",
        "Mileage": "150",
        "EngineV": "2.0",
        "Engine Type": "Petrol",
        "Registration": "yes",
        "Year": "2008",
        "Model": "320",
        **changes,
    }


def raw_listings():
    return pd.DataFrame([
        raw_car(
            Price=str(5000 + number * 1000),
            Mileage=str(200 - number * 3),
            Year=str(1995 + number),
            Model=f"Model {number % 4}",
        )
        for number in range(20)
    ])


def test_dataset_cleaning_normalizes_features_and_preserves_prices_and_units():
    raw = pd.DataFrame([
        raw_car(),
        raw_car(Brand=" bmw ", Body=" SEDAN ", **{"Engine Type": "petrol"}),
        raw_car(Price="300000", Model="S 600", Brand="Mercedes-Benz"),
        raw_car(Price="8000", EngineV="99.99", Mileage="277"),
        raw_car(Price="NA"),
    ])
    original = raw.copy(deep=True)
    cleaned, report = clean_data(raw, max_year=2020)
    assert list(cleaned.columns) == list(DATASET.columns)
    assert report["output_rows"] == 3
    assert report["duplicate_rows_removed"] == 1
    assert report["invalid_rows_removed"] == 1
    assert report["invalid_engine_volumes_set_missing"] == 1
    assert cleaned["selling_price"].max() == 300000
    assert cleaned.iloc[2]["mileage"] == 277
    assert pd.isna(cleaned.iloc[2]["engine_volume"])
    assert cleaned.iloc[0]["name"] == "BMW 320"
    pd.testing.assert_frame_equal(raw, original)


@pytest.mark.parametrize(
    "changes",
    [
        {"Price": "-1"},
        {"Mileage": "-1"},
        {"Mileage": "unknown"},
        {"Year": "2021"},
        {"Year": "2008.5"},
        {"EngineV": "inf"},
    ],
)
def test_dataset_rejects_invalid_numeric_records(changes):
    cleaned, report = clean_data(pd.DataFrame([raw_car(**changes)]), max_year=2020)
    assert cleaned.empty
    assert report["invalid_rows_removed"] == 1


def test_dataset_schema_errors_and_missing_features():
    with pytest.raises(ValueError, match="Missing required dataset columns: Model"):
        clean_data(pd.DataFrame([raw_car()]).drop(columns="Model"))
    cleaned, _ = clean_data(pd.DataFrame([raw_car(EngineV="NA", Model="", Mileage="")]))
    assert pd.isna(cleaned.iloc[0]["name"])
    assert pd.isna(cleaned.iloc[0]["engine_volume"])
    assert pd.isna(cleaned.iloc[0]["mileage"])


def test_dataset_pipeline_uses_separate_brand_model_and_training_only_statistics():
    data, _ = clean_data(raw_listings())
    splits, split_report = split_data(data)
    assert split_report["dataset"] == "used_cars"
    preprocessors = fit_preprocessors(splits["train"])
    for preprocessor in preprocessors.values():
        names = preprocessor.get_feature_names_out()
        assert any("categorical__brand_BMW" == name for name in names)
        assert any("categorical__model_" in name for name in names)
        assert not any("categorical__name_" in name for name in names)
        assert "numeric__engine_volume" in names
        assert not any("selling_price" in name for name in names)
    unknown = splits["validation"].copy()
    unknown["model"] = "Unseen model"
    for preprocessor in preprocessors.values():
        assert preprocessor.transform(unknown).shape[1] == preprocessor.transform(splits["train"]).shape[1]
    pipelines, report, _ = train_models(splits["train"], splits["validation"], preprocessors)
    assert report["dataset"] == "used_cars"
    assert report["currency"] == "USD"
    evaluated, _, segments = evaluate_model(
        pipelines[report["selected_model"]], splits["test"], splits["train"]
    )
    assert evaluated["currency"] == "USD"
    assert segments.groupby("dimension")["rows"].sum().eq(len(splits["test"])).all()
    summary = analyze_data(data)
    assert summary["numeric_summary"]["mileage"]["max"] == 200
    assert summary["categories"]["brand"][0]["category"] == "BMW"


def test_dataset_inference_uses_the_same_category_normalization_as_cleaning():
    data, _ = clean_data(raw_listings())
    changed_case = data.iloc[:1].copy()
    changed_case["brand"] = " bmw "
    changed_case["body"] = " SEDAN "
    changed_case["registration"] = " YES "
    changed_case["fuel"] = " petrol "
    for preprocessor in fit_preprocessors(data).values():
        np.testing.assert_allclose(
            preprocessor.transform(changed_case).toarray(),
            preprocessor.transform(data.iloc[:1]).toarray(),
        )


def test_dataset_cli_end_to_end_reloads_model_and_preserves_sources(tmp_path):
    raw_path = tmp_path / "raw.csv"
    raw_listings().to_csv(raw_path, index=False)
    original = raw_path.read_bytes()
    processed, models, reports = tmp_path / "processed", tmp_path / "models", tmp_path / "reports"
    commands = [
        [
            "src.clean_data", "--input", str(raw_path),
            "--output", str(processed / "cars_cleaned.csv"),
            "--report", str(processed / "cleaning_report.json"),
        ],
        ["src.split_data", "--input", str(processed / "cars_cleaned.csv"), "--output-dir", str(processed)],
        ["src.preprocessing", "--input-dir", str(processed), "--output-dir", str(models / "preprocessing")],
        [
            "src.train", "--input-dir", str(processed),
            "--preprocessing-dir", str(models / "preprocessing"),
            "--model-dir", str(models), "--report-dir", str(reports / "training"),
        ],
        [
            "src.evaluate", "--input-dir", str(processed), "--model-dir", str(models),
            "--training-report", str(reports / "training" / "training_report.json"),
            "--output-dir", str(reports / "evaluation"),
        ],
    ]
    for command in commands:
        subprocess.run(
            [sys.executable, "-m", *command], cwd=PROJECT_ROOT,
            check=True, capture_output=True, text=True,
        )
    assert raw_path.read_bytes() == original
    model_path = models / "price_pipeline.joblib"
    report = json.loads((reports / "evaluation" / "evaluation_report.json").read_text())
    assert report["model_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    test = pd.read_csv(processed / "test.csv")
    predictions = pd.read_csv(reports / "evaluation" / "test_predictions.csv")
    loaded = joblib.load(model_path)
    np.testing.assert_allclose(loaded.predict(test), predictions["predicted_price"])
    assert report["dataset"] == "used_cars"
    assert report["test_evaluated"] and report["model_unchanged"]
