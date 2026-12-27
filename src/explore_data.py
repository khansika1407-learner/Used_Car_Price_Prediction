"""Produce descriptive statistics and plots without modifying cleaned listings."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset_schema import ACTIVE_PROCESSED_DIR, ACTIVE_REPORT_DIR, schema_for


def _number(value):
    return None if pd.isna(value) else float(value)


def analyze_data(data: pd.DataFrame) -> dict:
    """Summarize a cleaned dataset; associations are descriptive, not causal."""
    schema = schema_for(data)
    missing_columns = sorted(set(schema.columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    if data.empty:
        raise ValueError("The cleaned dataset is empty.")
    numeric = data[schema.numeric_columns].apply(pd.to_numeric, errors="raise")
    for column in schema.numeric_columns:
        if not np.isfinite(numeric[column].dropna().to_numpy(dtype=float)).all():
            raise ValueError(f"{column} contains nonfinite values.")
    if numeric["selling_price"].isna().any() or numeric["selling_price"].le(0).any():
        raise ValueError("Prices must be present and positive.")
    if numeric[schema.mileage_column].lt(0).any():
        raise ValueError("Mileage cannot be negative.")

    numeric_summary = {}
    for column in schema.numeric_columns:
        values = numeric[column]
        numeric_summary[column] = {
            "count": int(values.count()),
            "missing": int(values.isna().sum()),
            "min": _number(values.min()),
            "mean": _number(values.mean()),
            "median": _number(values.median()),
            "max": _number(values.max()),
            "standard_deviation": _number(values.std()),
            "percentiles": {
                str(percentile): _number(values.quantile(percentile / 100))
                for percentile in [1, 25, 75, 90, 95, 99]
            },
        }

    categories = {}
    for column in schema.plot_categories:
        labels = data[column].astype("string")
        entries = []
        for category, count in labels.value_counts(dropna=False).items():
            prices = numeric.loc[
                labels.isna() if pd.isna(category) else labels.eq(category),
                "selling_price",
            ]
            entries.append(
                {
                    "category": None if pd.isna(category) else str(category),
                    "count": int(count),
                    "percentage": float(count / len(data) * 100),
                    "median_price": _number(prices.median()),
                }
            )
        categories[column] = entries

    name_counts = data["name"].value_counts()
    feature_columns = schema.group_columns
    feature_groups = data.groupby(feature_columns, dropna=False)["selling_price"].nunique()
    correlation = numeric.corr()
    return {
        "rows": len(data),
        "dataset": schema.name,
        "currency": schema.currency,
        "missing_values": {
            column: int(data[column].isna().sum()) for column in schema.columns
        },
        "exact_duplicate_rows": int(data[list(schema.columns)].duplicated().sum()),
        "numeric_summary": numeric_summary,
        "categories": categories,
        "car_names": {
            "unique": int(name_counts.size),
            "names_with_fewer_than_5_rows": int(name_counts.lt(5).sum()),
            "rows_with_names_seen_fewer_than_5_times": int(
                name_counts[name_counts.lt(5)].sum()
            ),
            "top_10": [
                {"name": str(name), "count": int(count)}
                for name, count in name_counts.head(10).items()
            ],
        },
        "feature_groups_with_different_prices": int(feature_groups.gt(1).sum()),
        "pearson_correlation": {
            column: {
                other: _number(correlation.loc[column, other])
                for other in schema.numeric_columns
            }
            for column in schema.numeric_columns
        },
        "limitations": [
            "Historical listing prices are not verified current transaction prices.",
            f"Prices follow the {schema.currency} dataset convention; no unit conversion is performed.",
            schema.mileage_label,
            "No listing dates or vehicle identifiers exist in this CSV.",
            "Identical features with different prices may be repeated listings or separate cars.",
            "Rare names and categories can have unreliable estimates.",
            "Group medians and correlations do not establish causal effects.",
            "Full-dataset exploration is descriptive only; do not tune models against future test results.",
            "Do not remove rare categories or expensive cars based solely on these summaries.",
            "No imputation, scaling, feature selection, splitting, or model training is performed.",
        ],
    }


def save_plots(data: pd.DataFrame, report: dict, output_dir: Path) -> list[Path]:
    """Save plots using a noninteractive backend suitable for local and CI runs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / "numeric_overview.png",
        output_dir / "category_counts.png",
    ]
    schema = schema_for(data)
    numeric = data[schema.numeric_columns].apply(pd.to_numeric, errors="raise")
    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.2}):
        figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
        price = numeric["selling_price"]
        low, high = float(price.min()), float(price.max())
        if low == high:
            low, high = low / 1.1, high * 1.1
        axes[0, 0].hist(price, bins=np.geomspace(low, high, 31), color="steelblue")
        axes[0, 0].set(
            title="Listing price distribution",
            xlabel=f"Price ({schema.currency}, logarithmic axis)",
            ylabel="Listings",
            xscale="log",
        )
        axes[0, 1].hist(numeric[schema.mileage_column].dropna(), bins=30, color="darkorange")
        axes[0, 1].set(
            title="Mileage distribution", xlabel=schema.mileage_label, ylabel="Listings"
        )
        by_year = numeric.groupby("year")["selling_price"].median()
        axes[1, 0].plot(by_year.index, by_year.values, marker="o", markersize=3)
        axes[1, 0].set(
            title="Median price by manufacturing year",
            xlabel="Manufacturing year",
            ylabel=f"Median price ({schema.currency})",
        )
        axes[1, 1].scatter(
            numeric[schema.mileage_column], price, alpha=0.25, s=10, color="seagreen"
        )
        axes[1, 1].set(
            title="Mileage versus listing price",
            xlabel=schema.mileage_label,
            ylabel=f"Price ({schema.currency}, logarithmic axis)",
            yscale="log",
        )
        figure.suptitle(f"Historical {schema.name} listings: descriptive exploration")
        try:
            figure.savefig(paths[0], dpi=150)
        finally:
            plt.close(figure)

        figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
        for axis, column in zip(axes.flat, schema.plot_categories):
            entries = report["categories"][column]
            bars = axis.barh(
                [entry["category"] or "(missing)" for entry in entries],
                [entry["count"] for entry in entries],
                color="steelblue",
            )
            axis.bar_label(bars, padding=3)
            axis.invert_yaxis()
            axis.set(title=column.replace("_", " ").title(), xlabel="Listings")
            axis.set_xlim(0, max(entry["count"] for entry in entries) * 1.2)
        figure.suptitle("Category representation (not model performance)")
        try:
            figure.savefig(paths[1], dpi=150)
        finally:
            plt.close(figure)
    return paths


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
        default=ACTIVE_REPORT_DIR / "eda",
    )
    args = parser.parse_args()
    output_paths = [
        args.output_dir / filename
        for filename in ["summary.json", "numeric_overview.png", "category_counts.png"]
    ]
    if args.input.resolve() in [path.resolve() for path in output_paths]:
        parser.error("Output files must not overwrite the input.")
    data = pd.read_csv(args.input)
    report = analyze_data(data)
    report["source_file"] = str(args.input.resolve())
    save_plots(data, report, args.output_dir)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    prices = report["numeric_summary"]["selling_price"]
    print(f"Analyzed {report['rows']} listings.")
    print(
        f"Price ({report['currency']}): median {prices['median']:,.0f}; mean {prices['mean']:,.0f}; "
        f"range {prices['min']:,.0f} to {prices['max']:,.0f}."
    )
    print(f"Summary and plots: {args.output_dir}")


if __name__ == "__main__":
    main()
