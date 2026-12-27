import json
import subprocess
import sys

import pandas as pd
import pytest

from src.clean_data import COLUMNS, PROJECT_ROOT
from src.split_data import FEATURE_COLUMNS, split_data


def listings():
    records = []
    for number in range(20):
        record = {
            "name": f"BMW Model {number}",
            "brand": "BMW",
            "model": f"Model {number}",
            "body": "sedan",
            "year": 2015,
            "selling_price": 10000 + number * 1000,
            "mileage": 50,
            "engine_volume": 2.0,
            "fuel": "Petrol",
            "registration": "yes",
        }
        records.append(record)
        if number % 3 == 0:
            records.append({**record, "selling_price": record["selling_price"] + 5000})
    return pd.DataFrame(records, columns=COLUMNS)


def test_matching_details_stay_together_and_every_row_is_preserved():
    data = listings()
    original = data.copy(deep=True)
    splits, report = split_data(data)
    names = {name: set(frame["name"]) for name, frame in splits.items()}
    assert names["train"].isdisjoint(names["validation"])
    assert names["train"].isdisjoint(names["test"])
    assert names["validation"].isdisjoint(names["test"])
    combined = pd.concat(splits.values()).sort_index()
    pd.testing.assert_frame_equal(combined, data)
    pd.testing.assert_frame_equal(data, original)
    assert report["input_groups"] == 20
    assert [report["splits"][name]["groups"] for name in splits] == [14, 3, 3]
    assert all(count == 0 for count in report["group_overlap_counts"].values())
    for frame in splits.values():
        assert list(frame.columns) == COLUMNS


def test_reproducible_and_independent_of_price():
    data = listings()
    first, _ = split_data(data, random_state=42)
    second, _ = split_data(data, random_state=42)
    changed_prices = data.copy()
    changed_prices["selling_price"] *= 2
    third, _ = split_data(changed_prices, random_state=42)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
        pd.testing.assert_frame_equal(
            first[name][FEATURE_COLUMNS], third[name][FEATURE_COLUMNS]
        )


def test_missing_feature_groups_and_repeated_indices_do_not_lose_rows():
    data = listings()
    data.loc[data["name"].eq("BMW Model 0"), "name"] = None
    data.loc[data["name"].isna(), "fuel"] = None
    data.index = [0] * len(data)
    splits, _ = split_data(data)
    assert sum(len(frame) for frame in splits.values()) == len(data)
    assert sum(frame["name"].isna().any() for frame in splits.values()) == 1
    assert sum(frame["name"].isna().sum() for frame in splits.values()) == 2


def test_minimum_group_count_and_invalid_schema():
    with pytest.raises(ValueError, match="four distinct"):
        split_data(listings().iloc[:4])
    with pytest.raises(ValueError, match="empty"):
        split_data(listings().iloc[:0])
    with pytest.raises(ValueError, match="Missing required columns: registration"):
        split_data(listings().drop(columns="registration"))
    splits, _ = split_data(listings().drop_duplicates("name").iloc[:4])
    assert all(not frame.empty for frame in splits.values())


def test_cli_persists_reproducible_files_without_changing_source(tmp_path):
    source = tmp_path / "cleaned.csv"
    listings().to_csv(source, index=False)
    source_bytes = source.read_bytes()
    destination = tmp_path / "splits"
    command = [
        sys.executable,
        "-m",
        "src.split_data",
        "--input",
        str(source),
        "--output-dir",
        str(destination),
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, capture_output=True, text=True)
    paths = [destination / f"{name}.csv" for name in ["train", "validation", "test"]]
    saved_bytes = [path.read_bytes() for path in paths]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, capture_output=True, text=True)
    assert [path.read_bytes() for path in paths] == saved_bytes
    assert source.read_bytes() == source_bytes
    assert sum(len(pd.read_csv(path)) for path in paths) == len(listings())
    report = json.loads((destination / "split_report.json").read_text())
    assert report["all_rows_assigned_once"]
    assert all(count == 0 for count in report["group_overlap_counts"].values())


def test_cli_refuses_to_overwrite_input(tmp_path):
    source = tmp_path / "train.csv"
    listings().to_csv(source, index=False)
    original = source.read_bytes()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.split_data",
            "--input",
            str(source),
            "--output-dir",
            str(tmp_path),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "must not overwrite" in result.stderr
    assert source.read_bytes() == original
