import pandas as pd
import pytest

from src.clean_data import COLUMNS, clean_data


def car(**changes):
    return {
        "Brand": "BMW", "Model": "320", "Body": "sedan",
        "Year": "2014", "Price": "45000", "Mileage": "70",
        "EngineV": "2.0", "Engine Type": "Diesel", "Registration": "yes",
        **changes,
    }


def test_normalizes_labels_and_removes_duplicates_without_mutating_input():
    raw = pd.DataFrame(
        [
            car(),
            car(
                Brand="  bmw ", Year="2014.0", Body=" SEDAN ",
                Registration=" YES ", **{"Engine Type": " DIESEL "},
            ),
        ]
    )
    original = raw.copy(deep=True)
    cleaned, report = clean_data(raw, max_year=2020)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["name"] == "BMW 320"
    assert cleaned.iloc[0]["fuel"] == "Diesel"
    assert report["duplicate_rows_removed"] == 1
    pd.testing.assert_frame_equal(raw, original)


@pytest.mark.parametrize(
    "changes",
    [
        {"Price": ""},
        {"Price": "not a price"},
        {"Price": "0"},
        {"Price": "-1"},
        {"Price": "inf"},
        {"Mileage": "-1"},
        {"Mileage": "unknown"},
        {"Mileage": "-inf"},
        {"Year": "2021"},
        {"Year": "1800"},
        {"Year": "2014.5"},
        {"Year": "unknown"},
        {"Year": "inf"},
    ],
)
def test_rejects_invalid_records(changes):
    cleaned, report = clean_data(pd.DataFrame([car(**changes)]), max_year=2020)
    assert cleaned.empty
    assert report["invalid_rows_removed"] == 1


def test_keeps_missing_features_zero_mileage_and_valid_expensive_cars():
    raw = pd.DataFrame(
        [
            car(Year="", Mileage="", Registration="", **{"Engine Type": ""}),
            car(Model="Luxury", Price="8900000", Mileage="0"),
        ]
    )
    cleaned, report = clean_data(raw, max_year=2020)
    assert len(cleaned) == 2
    assert pd.isna(cleaned.iloc[0]["year"])
    assert pd.isna(cleaned.iloc[0]["mileage"])
    assert report["missing_values_after_cleaning"]["fuel"] == 1
    assert cleaned.iloc[1]["selling_price"] == 8900000
    assert cleaned.iloc[1]["mileage"] == 0


def test_cleaning_counts_reconcile():
    raw = pd.DataFrame([car(), car(), car(Mileage="-1")])
    cleaned, report = clean_data(raw, max_year=2020)
    assert report["input_rows"] == (
        report["output_rows"]
        + report["invalid_rows_removed"]
        + report["duplicate_rows_removed"]
    )
    assert report["duplicate_rows_removed"] == 1


def test_requires_expected_columns():
    with pytest.raises(ValueError, match="Missing required dataset columns: Registration"):
        clean_data(pd.DataFrame([car()]).drop(columns="Registration"))


def test_empty_input_has_consistent_schema():
    cleaned, report = clean_data(pd.DataFrame(columns=list(car())), max_year=2020)
    assert cleaned.empty
    assert list(cleaned.columns) == COLUMNS
    assert report["input_rows"] == report["output_rows"] == 0
