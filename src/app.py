"""Streamlit interface for the saved historical used-car price pipeline."""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.dataset_schema import ACTIVE_MODEL_DIR, ACTIVE_PROCESSED_DIR, DATASET
from src.preprocessing import prepare_features


MODEL_PATH = ACTIVE_MODEL_DIR / "price_pipeline.joblib"
TRAIN_PATH = ACTIVE_PROCESSED_DIR / "train.csv"


def category_options(training: pd.DataFrame, column: str, *, brand=None) -> list[str]:
    rows = training if brand is None else training.loc[training["brand"].eq(brand)]
    return sorted(rows[column].dropna().astype(str).unique().tolist())


@st.cache_resource
def load_resources(model_path: str, train_path: str, revision: tuple):
    """Load only the project's trusted artifact; never fit or read held-out data."""
    pipeline = joblib.load(model_path)
    training = pd.read_csv(
        train_path, dtype={column: str for column in DATASET.categorical_features}
    )
    if set(getattr(pipeline, "feature_names_in_", [])) != set(DATASET.feature_columns):
        raise ValueError("The saved model does not use the used-car input schema.")
    prepare_features(training)
    if training.empty:
        raise ValueError("The training input file is empty.")
    for column in DATASET.categorical_features:
        if not category_options(training, column):
            raise ValueError(f"No training choices are available for {column}.")
    for column in DATASET.numeric_features:
        if training[column].dropna().empty:
            raise ValueError(f"No training values are available for {column}.")
    return pipeline, training


def build_input(training: pd.DataFrame, values: dict) -> pd.DataFrame:
    """Validate form inputs and return raw features for the complete pipeline."""
    frame = pd.DataFrame([values])
    normalized = prepare_features(frame)
    if normalized[list(DATASET.numeric_features)].isna().any().any():
        raise ValueError("Enter all numeric car details.")
    for column in DATASET.categorical_features:
        brand = normalized.iloc[0]["brand"] if column == "model" else None
        if normalized.iloc[0][column] not in category_options(training, column, brand=brand):
            raise ValueError(f"Choose a {column} available in the training data.")
    year = normalized.iloc[0]["year"]
    if not training["year"].min() <= year <= training["year"].max():
        raise ValueError("Manufacturing year must be within the historical training range.")
    return frame.loc[:, DATASET.feature_columns]


def predict_price(pipeline, inputs: pd.DataFrame) -> float:
    prediction = np.asarray(pipeline.predict(inputs), dtype=float)
    if prediction.shape != (1,) or not np.isfinite(prediction).all() or prediction[0] <= 0:
        raise ValueError("The model did not return a valid positive price for these details.")
    return float(prediction[0])


def main() -> None:
    st.set_page_config(page_title="Used-Car Price Estimator", layout="centered")
    st.title("Used-Car Price Estimator")
    st.caption("Historical used-car dataset | Saved Random Forest | Educational prototype")
    st.warning(
        "Historical estimate only: not a current Hyderabad valuation or a guaranteed "
        "sale price. Dollar labeling is a display convention; original currency provenance "
        "is unverified. No INR conversion is applied."
    )
    st.info(
        "Mileage uses the dataset's native values, not verified kilometers or miles. "
        "Do not convert your odometer reading using an assumed multiplier."
    )
    try:
        revision = tuple(
            (path.stat().st_mtime_ns, path.stat().st_size)
            for path in (MODEL_PATH, TRAIN_PATH)
        )
        pipeline, training = load_resources(str(MODEL_PATH), str(TRAIN_PATH), revision)
    except Exception as error:
        st.error(f"Cannot load the local model and training inputs: {error}")
        st.code(
            r".\.venv\Scripts\python.exe -m src.split_data" "\n"
            r".\.venv\Scripts\python.exe -m src.preprocessing" "\n"
            r".\.venv\Scripts\python.exe -m src.train",
            language="powershell",
        )
        st.caption(
            "First complete dataset setup and cleaning in README.md. "
            "Dataset artifacts are local-only and are not included in Git."
        )
        return

    brand = st.selectbox("Brand", category_options(training, "brand"))
    models = category_options(training, "model", brand=brand)
    if not models:
        st.error("This brand has no known models in the training data. Choose another brand.")
        return
    st.caption(
        f"Choices and defaults come from training data only. Manufacturing years: "
        f"{int(training['year'].min())}-{int(training['year'].max())}."
    )
    with st.form("car_details"):
        model = st.selectbox("Model", models)
        body = st.selectbox("Body type", category_options(training, "body"))
        year = st.number_input(
            "Manufacturing year",
            min_value=int(training["year"].min()),
            max_value=int(training["year"].max()),
            value=int(training["year"].median()),
            step=1,
        )
        mileage = st.number_input(
            "Mileage (native dataset units)",
            min_value=0.0,
            max_value=float(training["mileage"].max()),
            value=float(training["mileage"].median()),
            step=1.0,
        )
        engine = st.number_input(
            "Engine volume (source units)",
            min_value=0.1,
            max_value=10.0,
            value=float(training["engine_volume"].median()),
            step=0.1,
            help="Uses the same (0, 10] passenger-car sanity range as data preparation.",
        )
        fuel = st.selectbox("Fuel type", category_options(training, "fuel"))
        registration = st.selectbox(
            "Registration", category_options(training, "registration")
        )
        submitted = st.form_submit_button("Predict price")

    if submitted:
        try:
            inputs = build_input(training, {
                "brand": brand, "model": model, "body": body, "year": year,
                "mileage": mileage, "engine_volume": engine, "fuel": fuel,
                "registration": registration,
            })
            price = predict_price(pipeline, inputs)
        except (ValueError, TypeError) as error:
            st.error(f"Cannot predict: {error}")
        else:
            for column in DATASET.numeric_features:
                value = inputs.iloc[0][column]
                if not training[column].min() <= value <= training[column].max():
                    st.warning(f"{column} is outside the observed training range.")
            st.metric("Historical estimated price (dollar display)", f"${price:,.0f}")
            st.caption(
                "Individual errors can be much larger than the average test error. "
                "This is not a confidence interval or a current-market quote."
            )

    with st.expander("How this prediction works"):
        st.write(
            "The saved complete pipeline preprocesses your raw inputs and predicts "
            "with Random Forest. This app does not retrain, tune, or inspect test data."
        )
        st.write(
            "The recorded held-out evaluation had R-squared 0.8078 and MAE "
            "$3,009.87 on 625 cars. R-squared is not prediction accuracy."
        )
        st.write(
            "Listing dates and market location are unavailable. Brand-filtered models "
            "avoid unseen brand/model pairs, but other combinations may still be rare."
        )
