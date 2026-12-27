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

from src.clean_data import CATEGORY_LABELS, PROJECT_ROOT
from src.split_data import FEATURE_COLUMNS, SPLIT_NAMES


NUMERIC_FEATURES = ["year", "km_driven"]
CATEGORICAL_FEATURES = [
    column for column in FEATURE_COLUMNS if column not in NUMERIC_FEATURES
]


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Select inputs and normalize missing values without learning any statistics."""
    missing = sorted(set(FEATURE_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    features = data.loc[:, FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_FEATURES:
        values = (
            features[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .replace("", pd.NA)
        )
        if column in CATEGORY_LABELS:
            labels = CATEGORY_LABELS[column]
            values = values.map(
                lambda value: (
                    pd.NA
                    if pd.isna(value)
                    else labels.get(value.casefold(), value.casefold().title())
                )
            )
        features[column] = values.astype(object).where(values.notna(), np.nan)
    for column in NUMERIC_FEATURES:
        values = features[column].replace(r"^\s*$", np.nan, regex=True)
        values = pd.to_numeric(values, errors="raise").astype(float)
        if not np.isfinite(values.dropna().to_numpy()).all():
            raise ValueError(f"{column} contains nonfinite values.")
        features[column] = values
    if features["km_driven"].lt(0).any():
        raise ValueError("Mileage cannot be negative.")
    year = features["year"].dropna()
    if year.lt(1886).any() or year.mod(1).ne(0).any():
        raise ValueError("Manufacturing year must be a whole number from 1886 onward.")
    return features


def _feature_names(transformer, input_features):
    return np.asarray(FEATURE_COLUMNS, dtype=object)


def build_preprocessor(*, scale_numeric: bool) -> Pipeline:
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
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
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
    return data.loc[:, FEATURE_COLUMNS].copy(), target.copy()


def fit_preprocessors(training: pd.DataFrame) -> dict[str, Pipeline]:
    """Fit both preprocessors on training inputs only, excluding the target."""
    if training.empty:
        raise ValueError("Training data is empty.")
    inputs, _ = features_and_target(training)
    normalized = prepare_features(inputs)
    empty_numeric = [
        column for column in NUMERIC_FEATURES if normalized[column].isna().all()
    ]
    if empty_numeric:
        raise ValueError(
            f"Cannot learn training medians for entirely missing features: {', '.join(empty_numeric)}"
        )
    preprocessors = {
        "linear_regression": build_preprocessor(scale_numeric=True),
        "random_forest": build_preprocessor(scale_numeric=False),
    }
    for preprocessor in preprocessors.values():
        preprocessor.fit(inputs)
    return preprocessors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=PROJECT_ROOT / "data" / "processed"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "models" / "preprocessing"
    )
    args = parser.parse_args()
    paths = {name: args.input_dir / f"{name}.csv" for name in SPLIT_NAMES}
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    preprocessors = fit_preprocessors(frames["train"])
    report = {
        "purpose": "Historical listing-price prediction; not current Hyderabad valuation",
        "fit_split": "train",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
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
            "Full car names are encoded; brand/model parsing is not performed.",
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
