"""Normalize raw used-car data without target-based filtering."""

from datetime import date

import pandas as pd

from src.dataset_schema import DATASET, DATASET_SOURCE_URL


RAW_COLUMNS = {
    "Brand": "brand",
    "Price": "selling_price",
    "Body": "body",
    "Mileage": "mileage",
    "EngineV": "engine_volume",
    "Engine Type": "fuel",
    "Registration": "registration",
    "Year": "year",
    "Model": "model",
}
BRAND_LABELS = {
    brand.casefold(): brand
    for brand in ["Audi", "BMW", "Mercedes-Benz", "Mitsubishi", "Renault", "Toyota", "Volkswagen"]
}


def clean_dataset(
    raw: pd.DataFrame, *, max_year: int | None = None
) -> tuple[pd.DataFrame, dict]:
    max_year = date.today().year if max_year is None else max_year
    if max_year < 1886:
        raise ValueError("max_year must be at least 1886.")
    missing = sorted(set(RAW_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required dataset columns: {', '.join(missing)}")
    data = raw.loc[:, list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS).copy()
    for column in data.columns:
        data[column] = (
            data[column].astype("string").str.strip()
            .str.replace(r"\s+", " ", regex=True).replace("", pd.NA)
        )
        data[column] = data[column].mask(data[column].str.casefold().isin(["na", "nan", "null"]))
    data["brand"] = data["brand"].map(
        lambda value: pd.NA if pd.isna(value) else BRAND_LABELS.get(value.casefold(), value)
    ).astype("string")
    for column in ["body", "registration"]:
        data[column] = data[column].str.casefold()
    data["fuel"] = data["fuel"].str.title()
    data["name"] = data["brand"].str.cat(data["model"], sep=" ")
    reasons = {}
    for column in DATASET.numeric_columns:
        supplied = data[column].notna()
        number = pd.to_numeric(data[column], errors="coerce")
        reasons[f"invalid_{column}_number"] = (
            supplied & (number.isna() | number.isin([float("inf"), -float("inf")]))
        )
        data[column] = number
    reasons["missing_price"] = data["selling_price"].isna()
    reasons["nonpositive_price"] = data["selling_price"].le(0).fillna(False)
    reasons["negative_mileage"] = data["mileage"].lt(0).fillna(False)
    reasons["invalid_year"] = (
        data["year"].lt(1886) | data["year"].gt(max_year) | data["year"].mod(1).ne(0)
    ).fillna(False)
    # Volumes outside (0, 10] are implausible for this passenger-car dataset.
    bad_engine = (data["engine_volume"].le(0) | data["engine_volume"].gt(10)).fillna(False)
    data["engine_volume"] = data["engine_volume"].mask(bad_engine, pd.NA)
    invalid = pd.DataFrame(reasons, index=data.index).any(axis=1)
    valid = data.loc[~invalid, list(DATASET.columns)].copy()
    valid["year"] = valid["year"].astype("Int64")
    for column in ["mileage", "engine_volume", "selling_price"]:
        valid[column] = valid[column].astype("Float64")
    duplicates = int(valid.duplicated().sum())
    cleaned = valid.drop_duplicates().reset_index(drop=True)
    report = {
        "dataset": DATASET.name,
        "source_url": DATASET_SOURCE_URL,
        "currency": DATASET.currency,
        "input_rows": len(raw),
        "invalid_rows_removed": int(invalid.sum()),
        "duplicate_rows_removed": duplicates,
        "output_rows": len(cleaned),
        "max_year": max_year,
        "invalid_engine_volumes_set_missing": int(bad_engine.sum()),
        "invalid_reason_counts": {reason: int(mask.sum()) for reason, mask in reasons.items()},
        "missing_values_after_cleaning": {
            column: int(cleaned[column].isna().sum()) for column in DATASET.columns
        },
        "notes": [
            "Source: Subhabrata Nath's Used-Car-Price-Prediction dataset repository.",
            "USD is a display convention; original currency provenance is unverified.",
            "Mileage is retained in original dataset units; no kilometers/miles conversion is assumed.",
            "Engine volumes outside (0, 10] are set missing, not guessed or decimal-corrected.",
            "Missing input features remain unimputed until training.",
            "Expensive cars are retained; no full-dataset price or mileage quantile filtering.",
            "Manufacturing year is used directly; no listing date or car age is invented.",
            "No redistribution license was found; raw and derived data remain local.",
        ],
    }
    return cleaned, report
