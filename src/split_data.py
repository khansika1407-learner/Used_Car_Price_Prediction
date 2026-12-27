"""Create reproducible, group-disjoint train, validation, and test datasets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.clean_data import COLUMNS, PROJECT_ROOT
from src.dataset_schema import ACTIVE_PROCESSED_DIR, schema_for


FEATURE_COLUMNS = [column for column in COLUMNS if column != "selling_price"]
SPLIT_NAMES = ["train", "validation", "test"]


def split_data(
    data: pd.DataFrame, *, random_state: int = 42
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Split matching input-feature groups, never using prices for assignment."""
    schema = schema_for(data)
    missing_columns = sorted(set(schema.columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    if data.empty:
        raise ValueError("The cleaned dataset is empty.")

    # Include missing feature values so those rows cannot bypass grouping.
    groups = data.groupby(schema.group_columns, dropna=False, sort=False).ngroup().to_numpy()
    total_groups = len(np.unique(groups))
    if total_groups < 4:
        raise ValueError("At least four distinct feature groups are needed for three splits.")

    first_split = GroupShuffleSplit(
        n_splits=1, test_size=0.30, random_state=random_state
    )
    train_positions, holdout_positions = next(first_split.split(data, groups=groups))
    second_split = GroupShuffleSplit(
        n_splits=1, test_size=0.50, random_state=random_state
    )
    validation_relative, test_relative = next(
        second_split.split(
            data.iloc[holdout_positions], groups=groups[holdout_positions]
        )
    )
    positions = {
        "train": np.sort(train_positions),
        "validation": np.sort(holdout_positions[validation_relative]),
        "test": np.sort(holdout_positions[test_relative]),
    }
    group_sets = {
        name: set(groups[indices].tolist()) for name, indices in positions.items()
    }
    overlaps = {
        f"{left}_{right}": len(group_sets[left] & group_sets[right])
        for left, right in [
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        ]
    }
    assigned = np.concatenate(list(positions.values()))
    if (
        any(overlaps.values())
        or len(assigned) != len(data)
        or len(np.unique(assigned)) != len(data)
    ):
        raise RuntimeError("Split verification failed: overlapping groups or lost rows.")

    splits = {
        name: data.iloc[indices].loc[:, list(schema.columns)].copy()
        for name, indices in positions.items()
    }
    report = {
        "method": "Two-stage GroupShuffleSplit",
        "dataset": schema.name,
        "random_state": random_state,
        "grouping_columns": schema.group_columns,
        "target_column": "selling_price",
        "input_rows": len(data),
        "input_groups": total_groups,
        "requested_group_fractions": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "splits": {
            name: {
                "rows": len(splits[name]),
                "row_percentage": len(splits[name]) / len(data) * 100,
                "groups": len(group_sets[name]),
                "group_percentage": len(group_sets[name]) / total_groups * 100,
            }
            for name in SPLIT_NAMES
        },
        "group_overlap_counts": overlaps,
        "all_rows_assigned_once": True,
        "limitations": [
            "Group fractions are approximate because group counts must be integers.",
            "Row fractions can differ because matching-feature groups have different sizes.",
            "Matching details may describe different cars; no vehicle IDs are available.",
            "No listing dates exist, so this is not a time-based evaluation.",
            "Rare categories may be absent from training or a held-out split.",
            "No target stratification or price-based group assignment is performed.",
            "Fit preprocessing only on training data; do not tune against test results.",
            "Reordering or changing the source dataset can change split membership.",
        ],
    }
    return splits, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ACTIVE_PROCESSED_DIR / "cars_cleaned.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ACTIVE_PROCESSED_DIR,
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    output_paths = {
        name: args.output_dir / f"{name}.csv" for name in SPLIT_NAMES
    }
    report_path = args.output_dir / "split_report.json"
    if args.input.resolve() in [
        path.resolve() for path in [*output_paths.values(), report_path]
    ]:
        parser.error("Output files must not overwrite the input.")

    data = pd.read_csv(args.input)
    splits, report = split_data(data, random_state=args.random_state)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(output_paths[name], index=False)
    report["source_file"] = str(args.input.resolve())
    report["source_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    report["output_files"] = {
        name: str(path.resolve()) for name, path in output_paths.items()
    }
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, details in report["splits"].items():
        print(
            f"{name}: {details['rows']} rows ({details['row_percentage']:.2f}%), "
            f"{details['groups']} groups"
        )
    print("Verified: no shared feature groups; every input row assigned once.")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
