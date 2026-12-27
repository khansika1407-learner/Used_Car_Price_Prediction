"""Fit reusable preprocessing on training data for historical price prediction."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.split_data import SPLIT_NAMES
from src.dataset_schema import (
    ACTIVE_MODEL_DIR, ACTIVE_PROCESSED_DIR, DATASET, schema_for, schema_from_columns,
)
from src.dataset_cleaning import BRAND_LABELS


NUMERIC_FEATURES = list(DATASET.numeric_features)
CATEGORICAL_FEATURES = list(DATASET.categorical_features)


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Select inputs and normalize missing values without learning any statistics."""
    schema = schema_for(data)
    missing = sorted(set(schema.feature_columns) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    features = data.loc[:, schema.feature_columns].copy()
    for column in schema.categorical_features:
        values = (
            features[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .replace("", pd.NA)
        )
        if column == "fuel":
            values = values.str.title()
        elif column in ["body", "registration"]:
            values = values.str.casefold()
        elif column == "brand":
            values = values.map(
                lambda value: (
                    pd.NA if pd.isna(value) else BRAND_LABELS.get(value.casefold(), value)
                )
            )
        features[column] = values.astype(object).where(values.notna(), np.nan)
    for column in schema.numeric_features:
        values = features[column].replace(r"^\s*$", np.nan, regex=True)
        values = pd.to_numeric(values, errors="raise").astype(float)
        if not np.isfinite(values.dropna().to_numpy()).all():
            raise ValueError(f"{column} contains nonfinite values.")
        features[column] = values
    if features[schema.mileage_column].lt(0).any():
        raise ValueError("Mileage cannot be negative.")
    year = features["year"].dropna()
    if year.lt(1886).any() or year.mod(1).ne(0).any():
        raise ValueError("Manufacturing year must be a whole number from 1886 onward.")
    if "engine_volume" in features:
        engine = features["engine_volume"]
        if (engine.le(0) | engine.gt(10)).any():
            raise ValueError("Engine volume must be missing or within (0, 10].")
    return features


def _feature_names(transformer, input_features):
    return np.asarray(schema_from_columns(input_features).feature_columns, dtype=object)


def build_preprocessor(*, scale_numeric: bool, schema=DATASET) -> Pipeline:
    """Return an unfitted preprocessor; scaling is useful for Linear Regression."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__missing__",
                    keep_empty_features=True,
                ),
            ),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), list(schema.numeric_features)),
            ("categorical", categorical, list(schema.categorical_features)),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
    return Pipeline(
        [
            (
                "prepare",
                FunctionTransformer(
                    prepare_features, validate=False, feature_names_out=_feature_names
                ),
            ),
            ("columns", columns),
        ]
    )


def features_and_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return raw input columns and an untransformed, validated price target."""
    if "selling_price" not in data.columns:
        raise ValueError("Missing target column: selling_price")
    prepare_features(data)
    target = pd.to_numeric(data["selling_price"], errors="raise").astype(float)
    if not np.isfinite(target.to_numpy()).all() or target.le(0).any():
        raise ValueError("Target prices must be finite, present, and positive.")
    return data.loc[:, schema_for(data).feature_columns].copy(), target.copy()


def fit_preprocessors(training: pd.DataFrame) -> dict[str, Pipeline]:
    """Fit both preprocessors on training inputs only, excluding the target."""
    if training.empty:
        raise ValueError("Training data is empty.")
    inputs, _ = features_and_target(training)
    schema = schema_for(training)
    normalized = prepare_features(inputs)
    empty_numeric = [
        column for column in schema.numeric_features if normalized[column].isna().all()
    ]
    if empty_numeric:
        raise ValueError(
            f"Cannot learn training medians for entirely missing features: {', '.join(empty_numeric)}"
        )
    preprocessors = {
        "linear_regression": build_preprocessor(scale_numeric=True, schema=schema),
        "random_forest": build_preprocessor(scale_numeric=False, schema=schema),
    }
    for preprocessor in preprocessors.values():
        preprocessor.fit(inputs)
    return preprocessors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ACTIVE_PROCESSED_DIR
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ACTIVE_MODEL_DIR / "preprocessing"
    )
    args = parser.parse_args()
    paths = {name: args.input_dir / f"{name}.csv" for name in SPLIT_NAMES}
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    preprocessors = fit_preprocessors(frames["train"])
    schema = schema_for(frames["train"])
    report = {
        "purpose": "Historical listing-price prediction; not current-market valuation",
        "dataset": schema.name,
        "currency": schema.currency,
        "fit_split": "train",
        "numeric_features": list(schema.numeric_features),
        "categorical_features": list(schema.categorical_features),
        "target": "selling_price",
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in paths.items()
        },
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "preprocessors": {},
        "notes": [
            "Imputers, encoders, and scalers are fitted only on training inputs.",
            "Categorical missing values use a constant token; numeric values use training medians.",
            "Unseen categories are encoded as zeros for that category's block.",
            "Manufacturing year is used directly; no listing year or car age is invented.",
            "Separate brand/model fields are encoded; the derived display name is not an input.",
            "Validation and test features are transformed only to check compatibility.",
            "No regression model is trained and no held-out prediction scores are calculated.",
            "Load only trusted joblib artifacts.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, preprocessor in preprocessors.items():
        feature_names = preprocessor.get_feature_names_out().tolist()
        shapes = {}
        for split, frame in frames.items():
            inputs, _ = features_and_target(frame)
            transformed = preprocessor.transform(inputs)
            values = transformed.data if hasattr(transformed, "tocsr") else transformed
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite transformed values in {name}/{split}.")
            if transformed.shape != (len(frame), len(feature_names)):
                raise RuntimeError(f"Inconsistent transformed dimensions in {name}/{split}.")
            shapes[split] = list(transformed.shape)
        artifact_path = args.output_dir / f"{name}.joblib"
        joblib.dump(preprocessor, artifact_path)
        columns = preprocessor.named_steps["columns"]
        report["preprocessors"][name] = {
            "artifact": str(artifact_path.resolve()),
            "numeric_scaling": name == "linear_regression",
            "numeric_training_medians": (
                columns.named_transformers_["numeric"].named_steps["imputer"].statistics_.tolist()
            ),
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "transformed_shapes": shapes,
        }
        print(f"{name}: {len(feature_names)} features; shapes {shapes}")
    report_path = args.output_dir / "preprocessing_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Training-only preprocessing saved to: {args.output_dir}")


if __name__ == "__main__":
    from src.preprocessing import main as run_main

    run_main()
