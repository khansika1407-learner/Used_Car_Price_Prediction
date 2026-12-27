import pandas as pd
import pytest

from src.clean_data import COLUMNS, clean_data


def car(**changes):
    return {
        "name": "Maruti Swift VDI",
        "year": "2014",
        "selling_price": "450000",
        "km_driven": "70000",
        "fuel": "Diesel",
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "First Owner",
        **changes,
    }


def test_normalizes_labels_and_removes_duplicates_without_mutating_input():
    raw = pd.DataFrame(
        [
            car(),
            car(
                name="  Maruti   Swift VDI ",
                year="2014.0",
                fuel=" DIESEL ",
                transmission="manual",
                owner="first   OWNER",
            ),
        ]
    )
    original = raw.copy(deep=True)
    cleaned, report = clean_data(raw, max_year=2020)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["name"] == "Maruti Swift VDI"
    assert cleaned.iloc[0]["fuel"] == "Diesel"
    assert report["duplicate_rows_removed"] == 1
    pd.testing.assert_frame_equal(raw, original)


@pytest.mark.parametrize(
    "changes",
    [
        {"selling_price": ""},
        {"selling_price": "not a price"},
        {"selling_price": "0"},
        {"selling_price": "-1"},
        {"selling_price": "inf"},
        {"km_driven": "-1"},
        {"km_driven": "unknown"},
        {"km_driven": "-inf"},
        {"year": "2021"},
        {"year": "1800"},
        {"year": "2014.5"},
        {"year": "unknown"},
        {"year": "inf"},
    ],
)
def test_rejects_invalid_records(changes):
    cleaned, report = clean_data(pd.DataFrame([car(**changes)]), max_year=2020)
    assert cleaned.empty
    assert report["invalid_rows_removed"] == 1


def test_keeps_missing_features_zero_mileage_and_valid_expensive_cars():
    raw = pd.DataFrame(
        [
            car(year="", km_driven="", fuel="", owner=""),
            car(name="Luxury Car", selling_price="8900000", km_driven="0"),
        ]
    )
    cleaned, report = clean_data(raw, max_year=2020)
    assert len(cleaned) == 2
    assert pd.isna(cleaned.iloc[0]["year"])
    assert pd.isna(cleaned.iloc[0]["km_driven"])
    assert report["missing_values_after_cleaning"]["fuel"] == 1
    assert cleaned.iloc[1]["selling_price"] == 8900000
    assert cleaned.iloc[1]["km_driven"] == 0


def test_cleaning_is_idempotent_and_counts_reconcile():
    raw = pd.DataFrame([car(), car(), car(km_driven="-1")])
    cleaned, report = clean_data(raw, max_year=2020)
    again, second_report = clean_data(cleaned, max_year=2020)
    pd.testing.assert_frame_equal(cleaned, again)
    assert report["input_rows"] == (
        report["output_rows"]
        + report["invalid_rows_removed"]
        + report["duplicate_rows_removed"]
    )
    assert second_report["duplicate_rows_removed"] == 0


def test_requires_expected_columns():
    with pytest.raises(ValueError, match="Missing required columns: owner"):
        clean_data(pd.DataFrame([car()]).drop(columns="owner"))


def test_empty_input_has_consistent_schema():
    cleaned, report = clean_data(pd.DataFrame(columns=COLUMNS), max_year=2020)
    assert cleaned.empty
    assert list(cleaned.columns) == COLUMNS
    assert report["input_rows"] == report["output_rows"] == 0
