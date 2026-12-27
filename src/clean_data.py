"""Clean historical used-car listings without fitting model preprocessing."""

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from src.dataset_schema import ACTIVE_PROCESSED_DIR, ACTIVE_RAW_PATH, PROJECT_ROOT, DATASET
from src.dataset_cleaning import clean_dataset


COLUMNS = list(DATASET.columns)
NUMERIC_COLUMNS = DATASET.numeric_columns


def clean_data(
    raw: pd.DataFrame, *, max_year: int | None = None
) -> tuple[pd.DataFrame, dict]:
    """Return cleaned dataset rows; missing input features remain unimputed."""
    return clean_dataset(raw, max_year=max_year)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ACTIVE_RAW_PATH)
    parser.add_argument(
        "--output", type=Path, default=ACTIVE_PROCESSED_DIR / "cars_cleaned.csv"
    )
    parser.add_argument(
        "--report", type=Path, default=ACTIVE_PROCESSED_DIR / "cleaning_report.json"
    )
    parser.add_argument(
        "--max-year", type=int, default=date.today().year,
        help="Latest allowed manufacturing year; defaults to the current year.",
    )
    args = parser.parse_args()
    paths = [args.input.resolve(), args.output.resolve(), args.report.resolve()]
    if len(set(paths)) != len(paths):
        parser.error("Input, output, and report paths must be different.")
    raw = pd.read_csv(args.input, dtype="string", keep_default_na=False)
    cleaned, report = clean_data(raw, max_year=args.max_year)
    if cleaned.empty:
        raise ValueError("No valid rows remain; check the dataset and cleaning report inputs.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False)
    report["source_file"] = str(args.input.resolve())
    report["cleaned_file"] = str(args.output.resolve())
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Rows: {report['input_rows']} -> {report['output_rows']}; "
        f"invalid removed: {report['invalid_rows_removed']}; "
        f"duplicates removed: {report['duplicate_rows_removed']}"
    )
    print(f"Cleaned CSV: {args.output}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
