import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.evaluate import evaluate_model, save_diagnostics


def listings():
    return pd.DataFrame(
        {
            "name": ["Car A", "Car B", "Car C", None],
            "brand": ["BMW"] * 4,
            "model": ["A", "B", "C", None],
            "body": ["sedan"] * 4,
            "year": [2005, 2012, 2018, np.nan],
            "selling_price": [10000, 20000, 60000, 100000],
            "mileage": [20, 70, 120, np.nan],
            "engine_volume": [2.0, 3.0, 2.0, np.nan],
            "fuel": ["Petrol", "Diesel", "Petrol", None],
            "registration": ["yes", "no", "yes", "no"],
        }
    )


def training():
    data = listings().iloc[:2]
    return pd.concat([data.iloc[:1]] * 5 + [data.iloc[1:]], ignore_index=True)


def predictor():
    pipeline = Mock()
    pipeline.predict.return_value = np.array([9000, 15000, 60000, 120000])
    pipeline.fit.side_effect = AssertionError("Evaluation must not fit a model.")
    return pipeline


def test_evaluates_without_fitting_and_preserves_input_data():
    test = listings()
    original = test.copy(deep=True)
    pipeline = predictor()
    report, predictions, _ = evaluate_model(pipeline, test, training())
    assert report["metrics"]["mae"] == 6500
    assert report["metrics"]["nonpositive_predictions"] == 0
    np.testing.assert_array_equal(predictions["residual"], [1000, 5000, 0, -20000])
    np.testing.assert_array_equal(predictions["absolute_error"], [1000, 5000, 0, 20000])
    pipeline.fit.assert_not_called()
    assert "selling_price" not in pipeline.predict.call_args.args[0]
    pd.testing.assert_frame_equal(test, original)
    json.dumps(report, allow_nan=False)


def test_segment_counts_cover_all_test_rows_and_use_training_name_frequencies():
    report, _, segments = evaluate_model(predictor(), listings(), training())
    assert segments.groupby("dimension")["rows"].sum().eq(4).all()
    by_name = segments.loc[segments["dimension"].eq("car_name_training_frequency")]
    counts = by_name.set_index("segment")["rows"].to_dict()
    assert counts == {
        "At least 5 training examples": 1,
        "1-4 training examples": 1,
        "Unseen or missing car name": 2,
    }
    by_price = segments.loc[segments["dimension"].eq("actual_price")]
    assert by_price.set_index("segment").loc["Up to USD 10,000", "mae"] == 1000
    assert any(entry["segment"] == "(missing)" for entry in report["segment_metrics"])


def test_nonpositive_predictions_are_reported_without_clipping():
    pipeline = predictor()
    pipeline.predict.return_value = np.array([-100, 0, 60000, 100000])
    report, predictions, _ = evaluate_model(pipeline, listings(), training())
    assert report["metrics"]["nonpositive_predictions"] == 2
    assert predictions.iloc[0]["predicted_price"] == -100


def test_requires_sufficient_test_rows_and_finite_predictions():
    with pytest.raises(ValueError, match="two test rows"):
        evaluate_model(predictor(), listings().iloc[:1], training())
    pipeline = predictor()
    pipeline.predict.return_value = np.array([np.nan, 1, 2, 3])
    with pytest.raises(ValueError, match="finite"):
        evaluate_model(pipeline, listings(), training())


def test_saves_test_diagnostics(tmp_path):
    _, predictions, segments = evaluate_model(predictor(), listings(), training())
    path = tmp_path / "plots" / "test_diagnostics.png"
    save_diagnostics(predictions, segments, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.stat().st_size > 1000
