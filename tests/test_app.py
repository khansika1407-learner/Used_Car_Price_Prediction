import hashlib
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from src import app
from src.dataset_schema import PROJECT_ROOT, DATASET
from src.preprocessing import build_preprocessor


APP_PATH = PROJECT_ROOT / "app.py"


@pytest.fixture
def app_assets(tmp_path, monkeypatch):
    training = pd.DataFrame([
        {
            "brand": brand, "model": model, "body": "sedan",
            "year": 2000 + number, "mileage": 100.0 + number,
            "engine_volume": 2.0, "fuel": "Petrol", "registration": "yes",
            "selling_price": 10000.0 + number * 1000,
        }
        for number, (brand, model) in enumerate([
            ("Audi", "A3"), ("Audi", "A4"), ("BMW", "320"), ("BMW", "520"),
        ])
    ])
    pipeline = Pipeline([
        ("preprocessing", build_preprocessor(scale_numeric=False, schema=DATASET)),
        ("regressor", RandomForestRegressor(n_estimators=5, random_state=42)),
    ]).fit(training[DATASET.feature_columns], training["selling_price"])
    model_path, train_path = tmp_path / "model.joblib", tmp_path / "train.csv"
    joblib.dump(pipeline, model_path)
    training.to_csv(train_path, index=False)
    monkeypatch.setattr(app, "MODEL_PATH", model_path)
    monkeypatch.setattr(app, "TRAIN_PATH", train_path)
    return training, pipeline, model_path


def test_app_filters_models_predicts_raw_inputs_and_does_not_modify_model(app_assets):
    training, pipeline, model_path = app_assets
    before = hashlib.sha256(model_path.read_bytes()).hexdigest()
    page = AppTest.from_file(str(APP_PATH)).run()
    assert not page.exception
    assert not page.error
    assert not page.warning
    assert page.selectbox[1].options == ["A3", "A4"]
    page.selectbox[0].select("BMW").run()
    assert page.selectbox[1].options == ["320", "520"]
    page.button[0].click().run()
    assert not page.exception
    assert not page.error
    values = {
        "brand": "BMW", "model": "320", "body": "sedan",
        "year": 2001, "mileage": 101.5, "engine_volume": 2.0,
        "fuel": "Petrol", "registration": "yes",
    }
    expected = pipeline.predict(app.build_input(training, values))[0]
    assert page.metric[0].value == f"${expected:,.0f}"
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == before
    page.selectbox[0].select("Audi").run()
    assert not page.metric


@pytest.mark.parametrize("changes, message", [
    ({"model": "320"}, "Choose a model"),
    ({"mileage": -1}, "Mileage cannot be negative"),
    ({"engine_volume": 99.99}, "Engine volume"),
    ({"year": 2026}, "historical training range"),
    ({"mileage": np.nan}, "Enter all numeric"),
])
def test_app_rejects_invalid_details(app_assets, changes, message):
    training, _, _ = app_assets
    values = training.iloc[0].drop(labels="selling_price").to_dict()
    with pytest.raises(ValueError, match=message):
        app.build_input(training, {**values, **changes})


@pytest.mark.parametrize("prediction", [[-1], [0], [np.nan], [np.inf], [1, 2]])
def test_app_rejects_invalid_predictions(prediction):
    pipeline = Mock()
    pipeline.predict.return_value = prediction
    with pytest.raises(ValueError, match="valid positive price"):
        app.predict_price(pipeline, pd.DataFrame([{}]))
    pipeline.predict.assert_called_once()


def test_app_missing_model_shows_setup_guidance(app_assets, monkeypatch):
    monkeypatch.setattr(app, "MODEL_PATH", app.MODEL_PATH.with_name("missing.joblib"))
    page = AppTest.from_file(str(APP_PATH)).run()
    assert not page.exception
    assert "Cannot load" in page.error[0].value
    assert "src.train" in page.code[0].value
    assert not page.button


def test_app_rejects_a_model_with_the_wrong_schema(app_assets):
    _, _, model_path = app_assets
    wrong_model = DummyRegressor().fit(
        pd.DataFrame({"unrelated_feature": [100, 200]}), [1000, 2000]
    )
    joblib.dump(wrong_model, model_path)
    with pytest.raises(ValueError, match="used-car input schema"):
        app.load_resources(str(model_path), str(app.TRAIN_PATH), ("wrong-schema",))
