"""Train two regression candidates and compare historical-price validation errors."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.clean_data import PROJECT_ROOT
from src.preprocessing import features_and_target
from src.dataset_schema import (
    ACTIVE_MODEL_DIR, ACTIVE_PROCESSED_DIR, ACTIVE_REPORT_DIR, schema_for,
)


MODEL_NAMES = ["linear_regression", "random_forest"]


def regression_metrics(actual, predicted) -> dict:
    predicted = np.asarray(predicted, dtype=float)
    if predicted.shape != (len(actual),) or not np.isfinite(predicted).all():
        raise ValueError("Predictions must be finite and match the number of target rows.")
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "nonpositive_predictions": int((predicted <= 0).sum()),
    }


def train_models(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    preprocessors: dict[str, Pipeline],
    *,
    random_state: int = 42,
) -> tuple[dict[str, Pipeline], dict, pd.DataFrame]:
    """Fit estimators on training data, without refitting the supplied preprocessors."""
    if len(training) < 2 or len(validation) < 2:
        raise ValueError("Training and validation each need at least two rows.")
    if set(preprocessors) != set(MODEL_NAMES):
        raise ValueError("Provide exactly the linear_regression and random_forest preprocessors.")
    train_inputs, train_target = features_and_target(training)
    validation_inputs, validation_target = features_and_target(validation)
    schema = schema_for(training)
    if schema_for(validation) != schema:
        raise ValueError("Training and validation must use the same dataset schema.")
    estimators = {
        "median_baseline": DummyRegressor(strategy="median"),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(random_state=random_state, n_jobs=1),
    }
    pipelines = {}
    results = {}
    predictions = validation_inputs.reset_index(drop=True).copy()
    predictions["actual_price"] = validation_target.to_numpy()
    for name, estimator in estimators.items():
        preprocessor_name = "random_forest" if name == "median_baseline" else name
        preprocessor = deepcopy(preprocessors[preprocessor_name])
        transformed_training = preprocessor.transform(train_inputs)
        # Fit only the estimator: preprocessing remains exactly as saved.
        estimator.fit(transformed_training, train_target)
        pipeline = Pipeline(
            [("preprocessing", preprocessor), ("regressor", estimator)]
        )
        train_predictions = pipeline.predict(train_inputs)
        validation_predictions = pipeline.predict(validation_inputs)
        results[name] = {
            "training": regression_metrics(train_target, train_predictions),
            "validation": regression_metrics(validation_target, validation_predictions),
            "parameters": estimator.get_params(deep=False),
        }
        predictions[f"{name}_prediction"] = validation_predictions
        predictions[f"{name}_absolute_error"] = np.abs(
            validation_target.to_numpy() - validation_predictions
        )
        pipelines[name] = pipeline

    selected = min(
        MODEL_NAMES, key=lambda name: results[name]["validation"]["mae"]
    )
    baseline_mae = results["median_baseline"]["validation"]["mae"]
    selected_mae = results[selected]["validation"]["mae"]
    report = {
        "task": "Historical listing-price regression; not current-market valuation",
        "dataset": schema.name,
        "currency": schema.currency,
        "training_rows": len(training),
        "validation_rows": len(validation),
        "random_state": random_state,
        "models": results,
        "selected_model": selected,
        "selection_metric": f"validation MAE in {schema.currency}; lower is better",
        "selected_model_beats_baseline": selected_mae < baseline_mae,
        "selected_mae_improvement_over_baseline_percent": (
            (baseline_mae - selected_mae) / baseline_mae * 100
            if baseline_mae > 0
            else None
        ),
        "test_evaluated": False,
        "notes": [
            "Only Linear Regression and Random Forest are fitted as candidate models.",
            "A constant training-median predictor is included as a benchmark.",
            "Estimators use training data only; saved preprocessing is not refitted.",
            "Models use initial parameters; no hyperparameter search is performed.",
            "The lower-validation-MAE candidate is saved without retraining on validation.",
            "Training errors are included to help identify overfitting.",
            "Predictions are not clipped; nonpositive values are counted explicitly.",
            "No test file is read or scored by this training step.",
            "No listing year, car age, or current-market adjustment is invented.",
            "Load only trusted joblib files.",
        ],
    }
    return pipelines, report, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ACTIVE_PROCESSED_DIR
    )
    parser.add_argument(
        "--preprocessing-dir",
        type=Path,
        default=ACTIVE_MODEL_DIR / "preprocessing",
    )
    parser.add_argument(
        "--model-dir", type=Path, default=ACTIVE_MODEL_DIR
    )
    parser.add_argument(
        "--report-dir", type=Path, default=ACTIVE_REPORT_DIR / "training"
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    source_paths = {
        name: args.input_dir / f"{name}.csv" for name in ["train", "validation"]
    }
    source_hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in source_paths.items()
    }
    preprocessing_report_path = args.preprocessing_dir / "preprocessing_report.json"
    preprocessing_report = json.loads(
        preprocessing_report_path.read_text(encoding="utf-8")
    )
    if preprocessing_report.get("fit_split") != "train" or any(
        preprocessing_report["source_sha256"].get(name) != fingerprint
        for name, fingerprint in source_hashes.items()
    ):
        raise ValueError(
            "Saved preprocessing does not match these splits. Run src.preprocessing first."
        )
    frames = {name: pd.read_csv(path) for name, path in source_paths.items()}
    preprocessors = {
        name: joblib.load(args.preprocessing_dir / f"{name}.joblib")
        for name in MODEL_NAMES
    }
    pipelines, report, predictions = train_models(
        frames["train"],
        frames["validation"],
        preprocessors,
        random_state=args.random_state,
    )
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    candidate_dir = args.model_dir / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    for name, pipeline in pipelines.items():
        joblib.dump(pipeline, candidate_dir / f"{name}.joblib")
    selected_path = args.model_dir / "price_pipeline.joblib"
    joblib.dump(pipelines[report["selected_model"]], selected_path)
    report["source_sha256"] = source_hashes
    report["preprocessing_report_sha256"] = hashlib.sha256(
        preprocessing_report_path.read_bytes()
    ).hexdigest()
    report["selected_artifact"] = str(selected_path.resolve())
    report["versions"] = {
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    rows = [
        {
            "model": name,
            "training_mae": result["training"]["mae"],
            "validation_mae": result["validation"]["mae"],
            "validation_rmse": result["validation"]["rmse"],
            "validation_r2": result["validation"]["r2"],
            "validation_nonpositive_predictions": (
                result["validation"]["nonpositive_predictions"]
            ),
        }
        for name, result in report["models"].items()
    ]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.report_dir / "model_comparison.csv", index=False)
    predictions.to_csv(args.report_dir / "validation_predictions.csv", index=False)
    (args.report_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))
    print(f"Selected by validation MAE: {report['selected_model']}")
    if not report["selected_model_beats_baseline"]:
        print("Warning: selected candidate does not improve on the median baseline.")
    print(f"Saved complete prediction pipeline: {selected_path}")
    print("Test set not read or evaluated.")


if __name__ == "__main__":
    main()
