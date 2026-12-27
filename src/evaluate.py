"""Evaluate the frozen selected pipeline on held-out historical car listings."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clean_data import PROJECT_ROOT
from src.preprocessing import features_and_target, prepare_features
from src.train import MODEL_NAMES, regression_metrics
from src.dataset_schema import (
    ACTIVE_MODEL_DIR, ACTIVE_PROCESSED_DIR, ACTIVE_REPORT_DIR, schema_for,
)


def segment_metrics(predictions: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    """Describe errors in fixed bands, not thresholds chosen to improve scores."""
    schema = schema_for(predictions)
    training_names = training["name"].astype("string").str.strip().value_counts()
    name_frequency = predictions["name"].map(training_names).fillna(0)
    name_groups = pd.Series(
        np.select(
            [name_frequency.ge(5), name_frequency.gt(0)],
            ["At least 5 training examples", "1-4 training examples"],
            default="Unseen or missing car name",
        ),
        index=predictions.index,
    )
    price_low, price_high = schema.price_bands
    year_low, year_high = schema.year_bands
    mileage_low, mileage_high = schema.mileage_bands
    mileage_unit = "(dataset units)"
    segments = {
        "actual_price": pd.cut(
            predictions["actual_price"],
            [-np.inf, price_low, price_high, np.inf],
            labels=[
                f"Up to {schema.currency} {price_low:,}",
                f"{schema.currency} {price_low:,}-{price_high:,}",
                f"Above {schema.currency} {price_high:,}",
            ],
        ),
        "manufacturing_year": pd.cut(
            pd.to_numeric(predictions["year"]),
            [-np.inf, year_low, year_high, np.inf],
            labels=[f"Up to {year_low}", f"{year_low + 1}-{year_high}", f"{year_high + 1} onward"],
        ),
        "kilometers_driven": pd.cut(
            pd.to_numeric(predictions[schema.mileage_column]),
            [-np.inf, mileage_low, mileage_high, np.inf],
            labels=[
                f"Up to {mileage_low:,} {mileage_unit}",
                f"{mileage_low:,}-{mileage_high:,} {mileage_unit}",
                f"Above {mileage_high:,} {mileage_unit}",
            ],
        ),
        "car_name_training_frequency": name_groups,
        "fuel": predictions["fuel"],
    }
    segments.update({
        column: predictions[column]
        for column in schema.plot_categories if column != "fuel"
    })
    rows = []
    for dimension, labels in segments.items():
        labels = labels.astype("string").fillna("(missing)")
        for label in labels.unique():
            group = predictions.loc[labels.eq(label)]
            rows.append(
                {
                    "dimension": dimension,
                    "segment": str(label),
                    "rows": len(group),
                    "mae": float(group["absolute_error"].mean()),
                    "median_absolute_error": float(group["absolute_error"].median()),
                    "rmse": float(np.sqrt(np.mean(group["residual"] ** 2))),
                    "mean_residual": float(group["residual"].mean()),
                }
            )
    return pd.DataFrame(rows)


def evaluate_model(
    pipeline, test: pd.DataFrame, training: pd.DataFrame
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Predict only; never fit, modify, or select a model using the test set."""
    if len(test) < 2:
        raise ValueError("At least two test rows are required.")
    inputs, actual = features_and_target(test)
    schema = schema_for(test)
    predicted = pipeline.predict(inputs)
    metrics = regression_metrics(actual, predicted)
    predictions = test.loc[:, schema.group_columns].reset_index(drop=True).copy()
    predictions["actual_price"] = actual.to_numpy()
    predictions["predicted_price"] = np.asarray(predicted, dtype=float)
    predictions["residual"] = predictions["actual_price"] - predictions["predicted_price"]
    predictions["absolute_error"] = predictions["residual"].abs()
    segments = segment_metrics(predictions, training)
    report = {
        "task": "Held-out historical listing-price evaluation",
        "dataset": schema.name,
        "currency": schema.currency,
        "test_evaluated": True,
        "test_rows": len(test),
        "metrics": metrics,
        "absolute_error_percentiles": {
            str(percentile): float(predictions["absolute_error"].quantile(percentile / 100))
            for percentile in [50, 90, 95, 99]
        },
        "segment_metrics": segments.to_dict(orient="records"),
        "notes": [
            "The already-selected pipeline is evaluated without fitting or tuning.",
            f"Prices and errors are in {schema.currency}; predictions are not clipped.",
            schema.mileage_label,
            "Residual = actual price - predicted price; positive means underestimation.",
            "Price, manufacturing-year, and mileage bands are fixed descriptive groups.",
            "Car-name frequencies are calculated from training data only.",
            "Small error-analysis groups may have unstable metrics.",
            "Error percentiles are not calibrated prediction intervals.",
            "No listing dates exist; this is not a future-market or current Hyderabad evaluation.",
            "Do not change model selection or tune parameters using these test results.",
        ],
    }
    return report, predictions, segments


def save_diagnostics(predictions: pd.DataFrame, segments: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    currency = schema_for(predictions).currency
    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.2}):
        figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
        actual = predictions["actual_price"]
        predicted = predictions["predicted_price"]
        limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
        if limits[0] == limits[1]:
            limits = [limits[0] - 1, limits[1] + 1]
        axes[0, 0].scatter(actual, predicted, s=15, alpha=0.45)
        axes[0, 0].plot(limits, limits, linestyle="--", color="black", label="Perfect prediction")
        axes[0, 0].set(
            title="Actual versus predicted test prices",
            xlabel=f"Actual price ({currency})",
            ylabel=f"Predicted price ({currency})",
        )
        axes[0, 0].legend()
        axes[0, 1].scatter(predicted, predictions["residual"], s=15, alpha=0.45)
        axes[0, 1].axhline(0, linestyle="--", color="black")
        axes[0, 1].set(
            title="Residuals: positive means underestimation",
            xlabel=f"Predicted price ({currency})",
            ylabel=f"Actual - predicted ({currency})",
        )
        axes[1, 0].hist(predictions["absolute_error"], bins=30, color="darkorange")
        axes[1, 0].set(
            title="Absolute test errors", xlabel=f"Absolute error ({currency})", ylabel="Cars"
        )
        price_segments = segments.loc[segments["dimension"].eq("actual_price")]
        bars = axes[1, 1].barh(
            price_segments["segment"], price_segments["mae"], color="seagreen"
        )
        axes[1, 1].bar_label(
            bars,
            labels=[f"n={count}" for count in price_segments["rows"]],
            padding=3,
        )
        axes[1, 1].set(
            title="MAE by actual-price band", xlabel=f"Mean absolute error ({currency})"
        )
        axes[1, 1].set_xlim(0, max(price_segments["mae"].max() * 1.25, 1))
        figure.suptitle("Frozen selected model: historical held-out test evaluation")
        try:
            figure.savefig(path, dpi=150)
        finally:
            plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ACTIVE_PROCESSED_DIR
    )
    parser.add_argument(
        "--model-dir", type=Path, default=ACTIVE_MODEL_DIR
    )
    parser.add_argument(
        "--training-report",
        type=Path,
        default=ACTIVE_REPORT_DIR / "training" / "training_report.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ACTIVE_REPORT_DIR / "evaluation"
    )
    args = parser.parse_args()
    training_report = json.loads(args.training_report.read_text(encoding="utf-8"))
    selected = training_report["selected_model"]
    if selected not in MODEL_NAMES:
        raise ValueError("The training report does not identify an expected candidate.")
    for name, fingerprint in training_report["source_sha256"].items():
        source = args.input_dir / f"{name}.csv"
        if hashlib.sha256(source.read_bytes()).hexdigest() != fingerprint:
            raise ValueError(f"{name} split changed since model training.")

    preprocessing_path = args.model_dir / "preprocessing" / "preprocessing_report.json"
    if (
        hashlib.sha256(preprocessing_path.read_bytes()).hexdigest()
        != training_report["preprocessing_report_sha256"]
    ):
        raise ValueError("Preprocessing report changed since model training.")
    preprocessing_report = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    test_path = args.input_dir / "test.csv"
    test_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if preprocessing_report["source_sha256"]["test"] != test_hash:
        raise ValueError("Test split does not match the original held-out data.")
    model_path = args.model_dir / "price_pipeline.joblib"
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    candidate_path = args.model_dir / "candidates" / f"{selected}.joblib"
    if hashlib.sha256(candidate_path.read_bytes()).hexdigest() != model_hash:
        raise ValueError("Selected pipeline does not match the saved selected candidate.")

    pipeline = joblib.load(model_path)
    training = pd.read_csv(args.input_dir / "train.csv")
    test = pd.read_csv(test_path)
    report, predictions, segments = evaluate_model(pipeline, test, training)
    report.update(
        {
            "selected_model": selected,
            "model_sha256": model_hash,
            "test_sha256": test_hash,
            "training_report_sha256": hashlib.sha256(
                args.training_report.read_bytes()
            ).hexdigest(),
            "validation_metrics_at_selection": training_report["models"][selected]["validation"],
            "model_unchanged": True,
            "test_data_unchanged": True,
        }
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "test_predictions.csv", index=False)
    segments.to_csv(args.output_dir / "segment_metrics.csv", index=False)
    predictions.nlargest(20, "absolute_error").to_csv(
        args.output_dir / "largest_errors.csv", index=False
    )
    save_diagnostics(predictions, segments, args.output_dir / "test_diagnostics.png")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != model_hash:
        raise RuntimeError("The model artifact changed during evaluation.")
    if hashlib.sha256(test_path.read_bytes()).hexdigest() != test_hash:
        raise RuntimeError("The test data changed during evaluation.")
    (args.output_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    metrics = report["metrics"]
    currency = report["currency"]
    print(
        f"{selected}, {len(test)} test cars: MAE {currency} {metrics['mae']:,.2f}; "
        f"RMSE {currency} {metrics['rmse']:,.2f}; R-squared {metrics['r2']:.4f}."
    )
    print(f"Nonpositive predictions: {metrics['nonpositive_predictions']}")
    print(f"Reports and plots: {args.output_dir}")
    print("Verified: saved model and test data unchanged; no fitting or tuning.")


if __name__ == "__main__":
    main()
