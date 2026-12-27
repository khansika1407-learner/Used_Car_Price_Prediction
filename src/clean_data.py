"""Clean historical CarDekho listings without fitting model preprocessing."""

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    "name",
    "year",
    "selling_price",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
]
NUMERIC_COLUMNS = ["year", "selling_price", "km_driven"]
CATEGORY_LABELS = {
    "fuel": {
        "petrol": "Petrol",
        "diesel": "Diesel",
        "cng": "CNG",
        "lpg": "LPG",
        "electric": "Electric",
    },
    "seller_type": {
        "individual": "Individual",
        "dealer": "Dealer",
        "trustmark dealer": "Trustmark Dealer",
    },
    "transmission": {"manual": "Manual", "automatic": "Automatic"},
    "owner": {
        "first owner": "First Owner",
        "second owner": "Second Owner",
        "third owner": "Third Owner",
        "fourth & above owner": "Fourth & Above Owner",
        "test drive car": "Test Drive Car",
    },
}


def clean_data(
    raw: pd.DataFrame, *, max_year: int | None = None
) -> tuple[pd.DataFrame, dict]:
    """Return cleaned rows and counts; missing input features remain unimputed."""
    max_year = date.today().year if max_year is None else max_year
    if max_year < 1886:
        raise ValueError("max_year must be at least 1886.")
    missing_columns = sorted(set(COLUMNS) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    data = raw.loc[:, COLUMNS].copy()
    for column in COLUMNS:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .replace("", pd.NA)
        )

    for column, labels in CATEGORY_LABELS.items():
        data[column] = data[column].map(
            lambda value: (
                pd.NA
                if pd.isna(value)
                else labels.get(value.casefold(), value.casefold().title())
            )
        ).astype("string")

    reasons = {}
    for column in NUMERIC_COLUMNS:
        supplied = data[column].notna()
        numeric = pd.to_numeric(data[column], errors="coerce")
        reasons[f"invalid_{column}_number"] = (
            supplied & (numeric.isna() | numeric.isin([float("inf"), -float("inf")]))
        )
        data[column] = numeric

    reasons["missing_price"] = data["selling_price"].isna()
    reasons["nonpositive_price"] = data["selling_price"].le(0).fillna(False)
    reasons["negative_mileage"] = data["km_driven"].lt(0).fillna(False)
    reasons["invalid_year"] = (
        data["year"].lt(1886)
        | data["year"].gt(max_year)
        | data["year"].mod(1).ne(0)
    ).fillna(False)
    invalid = pd.DataFrame(reasons, index=data.index).any(axis=1)
    valid = data.loc[~invalid].copy()
    valid["year"] = valid["year"].astype("Int64")
    valid["selling_price"] = valid["selling_price"].astype("Float64")
    valid["km_driven"] = valid["km_driven"].astype("Float64")
    duplicate_count = int(valid.duplicated().sum())
    cleaned = valid.drop_duplicates().reset_index(drop=True)

    report = {
        "input_rows": len(raw),
        "invalid_rows_removed": int(invalid.sum()),
        "duplicate_rows_removed": duplicate_count,
        "output_rows": len(cleaned),
        "max_year": max_year,
        "invalid_reason_counts": {
            reason: int(mask.sum()) for reason, mask in reasons.items()
        },
        "missing_values_after_cleaning": {
            column: int(cleaned[column].isna().sum()) for column in COLUMNS
        },
        "notes": [
            "Invalid reason counts can overlap for the same row.",
            "Duplicates are identical across all eight columns after normalization.",
            "Missing input features remain missing; fit imputation on training data only.",
            "Valid high prices and high mileage are retained; no learned outlier cutoffs.",
            "No listing date is provided. The year limit is a sanity check, not a listing date.",
            "No car-age feature or brand/model parsing is performed during cleaning.",
        ],
    }
    return cleaned, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "CAR DETAILS FROM CAR DEKHO.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "cars_cleaned.csv",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "cleaning_report.json",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=date.today().year,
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
