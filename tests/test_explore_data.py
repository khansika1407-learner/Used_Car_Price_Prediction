import json

import pandas as pd
import pytest

from src.explore_data import analyze_data, save_plots


def listings():
    return pd.DataFrame(
        {
            "name": ["Car A", "Car A", "Car B"],
            "brand": ["BMW"] * 3,
            "model": ["A", "A", "B"],
            "body": ["sedan", "sedan", "crossover"],
            "year": [2015, 2015, 2020],
            "selling_price": [10000, 20000, 90000],
            "mileage": [50, 50, 0],
            "engine_volume": [2.0, 2.0, 3.0],
            "fuel": ["Petrol", "Petrol", "Diesel"],
            "registration": ["yes", "yes", "no"],
        }
    )


def test_reports_price_skew_category_representation_and_possible_relistings():
    data = listings()
    original = data.copy(deep=True)
    report = analyze_data(data)
    assert report["numeric_summary"]["selling_price"]["median"] == 20000
    assert report["numeric_summary"]["selling_price"]["mean"] == 40000
    assert report["categories"]["fuel"][0]["count"] == 2
    assert report["categories"]["fuel"][0]["median_price"] == 15000
    assert report["car_names"]["unique"] == 2
    assert report["car_names"]["names_with_fewer_than_5_rows"] == 2
    assert report["feature_groups_with_different_prices"] == 1
    pd.testing.assert_frame_equal(data, original)


def test_missing_features_and_undefined_correlations_are_json_safe():
    data = listings().iloc[:1].copy()
    data["year"] = float("nan")
    data["fuel"] = pd.NA
    report = analyze_data(data)
    assert report["numeric_summary"]["year"]["median"] is None
    assert report["categories"]["fuel"][0]["category"] is None
    assert report["pearson_correlation"]["year"]["selling_price"] is None
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("price", [0, -1, float("nan"), float("inf")])
def test_rejects_invalid_prices(price):
    data = listings()
    data["selling_price"] = data["selling_price"].astype(float)
    data.loc[0, "selling_price"] = price
    with pytest.raises(ValueError):
        analyze_data(data)


def test_reports_missing_columns_and_empty_data():
    with pytest.raises(ValueError, match="Missing required columns: fuel"):
        analyze_data(listings().drop(columns="fuel"))
    with pytest.raises(ValueError, match="empty"):
        analyze_data(listings().iloc[:0])


@pytest.mark.parametrize("single_row", [False, True])
def test_saves_plots_including_constant_price_case(tmp_path, single_row):
    data = listings().iloc[:1] if single_row else listings()
    report = analyze_data(data)
    paths = save_plots(data, report, tmp_path)
    assert len(paths) == 2
    for path in paths:
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert path.stat().st_size > 1000
