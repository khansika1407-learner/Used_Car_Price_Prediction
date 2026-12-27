import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    NUMERIC_FEATURES,
    features_and_target,
    fit_preprocessors,
    prepare_features,
)
from src.clean_data import PROJECT_ROOT


def listings():
    return pd.DataFrame(
        {
            "name": ["BMW 320", "BMW 520", "BMW 320"],
            "brand": ["BMW"] * 3,
            "model": ["320", "520", "320"],
            "body": ["sedan"] * 3,
            "year": [2010, 2020, np.nan],
            "selling_price": [100000, 500000, 200000],
            "mileage": [10, 30, np.nan],
            "engine_volume": [2.0, 3.0, np.nan],
            "fuel": ["Petrol", "Diesel", None],
            "registration": ["yes", "no", "yes"],
        }
    )


def dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def test_training_medians_and_scaling_are_not_changed_by_holdout():
    training = listings()
    preprocessors = fit_preprocessors(training)
    holdout = training.iloc[:1].copy()
    holdout["year"] = 2026
    holdout["mileage"] = 1000
    for name, preprocessor in preprocessors.items():
        numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
        np.testing.assert_allclose(numeric.named_steps["imputer"].statistics_, [2015, 20, 2.5])
        before = preprocessor.transform(training)
        preprocessor.transform(holdout)
        np.testing.assert_allclose(dense(before), dense(preprocessor.transform(training)))
        if name == "linear_regression":
            np.testing.assert_allclose(numeric.named_steps["scaler"].mean_, [2015, 20, 2.5])
            np.testing.assert_allclose(dense(before)[:, :3].mean(axis=0), [0, 0, 0], atol=1e-10)
        else:
            np.testing.assert_allclose(dense(before)[:, :3], [[2010, 10, 2], [2020, 30, 3], [2015, 20, 2.5]])


def test_unknown_categories_and_missing_features_keep_dimensions():
    training = listings()
    unknown = training.iloc[:1].copy()
    unknown["model"] = "Never Seen Model"
    unknown["fuel"] = "Electric"
    unknown["year"] = np.nan
    unknown["mileage"] = np.nan
    for preprocessor in fit_preprocessors(training).values():
        expected_columns = preprocessor.transform(training).shape[1]
        actual = preprocessor.transform(unknown)
        assert actual.shape == (1, expected_columns)
        assert np.isfinite(dense(actual)).all()
        encoder = (
            preprocessor.named_steps["columns"]
            .named_transformers_["categorical"]
            .named_steps["encoder"]
        )
        assert "Never Seen Model" not in encoder.categories_[1]


def test_target_is_excluded_and_inputs_are_not_mutated():
    data = listings()
    original = data.copy(deep=True)
    inputs, target = features_and_target(data)
    assert "selling_price" not in inputs
    pd.testing.assert_series_equal(target, original["selling_price"].astype(float))
    changed = data.copy()
    changed["selling_price"] *= 10
    first = fit_preprocessors(data)
    second = fit_preprocessors(changed)
    for name in first:
        np.testing.assert_allclose(
            dense(first[name].transform(inputs)), dense(second[name].transform(inputs))
        )
        assert not any("selling_price" in feature for feature in first[name].get_feature_names_out())
    pd.testing.assert_frame_equal(data, original)


def test_normalizes_whitespace_case_and_nullable_missing_values():
    data = listings().astype({"model": "string", "fuel": "string"})
    data.loc[0, "model"] = "  Model   A "
    data.loc[0, "fuel"] = " PETROL "
    data.loc[0, "mileage"] = np.nan
    normalized = prepare_features(data)
    assert normalized.loc[0, "model"] == "Model A"
    assert normalized.loc[0, "fuel"] == "Petrol"
    assert pd.isna(normalized.loc[0, "mileage"])
    assert pd.isna(normalized.loc[2, "fuel"])


def test_saved_preprocessors_reload_with_identical_transformations(tmp_path):
    data = listings()
    for name, preprocessor in fit_preprocessors(data).items():
        path = tmp_path / f"{name}.joblib"
        joblib.dump(preprocessor, path)
        loaded = joblib.load(path)
        np.testing.assert_allclose(
            dense(preprocessor.transform(data)), dense(loaded.transform(data))
        )
        np.testing.assert_array_equal(
            preprocessor.get_feature_names_out(), loaded.get_feature_names_out()
        )


def test_cli_artifacts_reload_outside_the_training_process(tmp_path):
    inputs = tmp_path / "splits"
    inputs.mkdir()
    data = listings()
    for name in ["train", "validation", "test"]:
        data.to_csv(inputs / f"{name}.csv", index=False)
    output = tmp_path / "preprocessing"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.preprocessing",
            "--input-dir",
            str(inputs),
            "--output-dir",
            str(output),
        ],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    expected = fit_preprocessors(data)
    for name, preprocessor in expected.items():
        loaded = joblib.load(output / f"{name}.joblib")
        np.testing.assert_allclose(
            dense(loaded.transform(data)), dense(preprocessor.transform(data))
        )


@pytest.mark.parametrize("price", [0, -1, np.nan, np.inf])
def test_rejects_invalid_targets(price):
    data = listings()
    data["selling_price"] = data["selling_price"].astype(float)
    data.loc[0, "selling_price"] = price
    with pytest.raises(ValueError, match="Target prices"):
        features_and_target(data)


def test_rejects_missing_columns_and_unlearnable_numeric_features():
    with pytest.raises(ValueError, match="Missing required features: registration"):
        prepare_features(listings().drop(columns="registration"))
    with pytest.raises(ValueError, match="Missing target"):
        features_and_target(listings().drop(columns="selling_price"))
    with pytest.raises(ValueError, match="empty"):
        fit_preprocessors(listings().iloc[:0])
    data = listings()
    data[NUMERIC_FEATURES] = np.nan
    with pytest.raises(ValueError, match="entirely missing"):
        fit_preprocessors(data)
