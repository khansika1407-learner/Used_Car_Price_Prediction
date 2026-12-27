# Used-Car Price Prediction

Historical price-prediction project using the raw dataset available in
[Subhabrata Nath's dataset repository](https://github.com/subha996/Used-Car-Price-Prediction).

The active dataset is the used-car dataset. Previous dataset files, models,
and reports have been removed; only the current workflow is retained.

## Setup and dataset

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Path data\raw -Force
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/subha996/Used-Car-Price-Prediction/main/data/Car_Raw_Data.csv' -OutFile data\raw\cars.csv
```

The source has 4,345 rows and these columns:

`Brand`, `Price`, `Body`, `Mileage`, `EngineV`, `Engine Type`,
`Registration`, `Year`, and `Model`.

Initial cleaning produced **4,123 rows**: 172 rows with missing prices and 50
normalized duplicate rows were removed. Missing input features are retained for
training-only imputation. The group-aware split has 2,883 training rows,
615 validation rows, and 625 test rows.

No redistribution license was found in the source repository. Public access is
not a redistribution license. The downloaded CSV and all dataset-derived data,
models, and reports are ignored by Git; clarify permissions before publishing
them. The download command is for local study using the author's public source.

## Run the active workflow

```powershell
.\.venv\Scripts\python.exe -m src.clean_data
.\.venv\Scripts\python.exe -m src.explore_data
.\.venv\Scripts\python.exe -m src.split_data
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m pytest
```

Each command is a separate stage. Run them in order and stop if a stage fails.

| Stage | Behavior |
| --- | --- |
| Cleaning | Normalize fields, reject invalid records, remove duplicates, retain expensive cars |
| EDA | Describe data without changing it |
| Splitting | Group matching car details into approximately 70/15/15 train/validation/test sets |
| Preprocessing | Fit numeric medians, categorical encoding, and optional scaling on training only |
| Training | Compare Linear Regression and Random Forest with a median-price benchmark |
| Evaluation | Score the frozen, validation-selected model on the held-out test set |

Separate brand and model fields are used directly. Body, fuel, and registration
are categorical inputs; year, mileage, and engine volume are numeric inputs.
The derived `name` is for reporting and grouping, not an extra encoded model feature.

No target-based outlier filtering is applied. Engine volumes
outside `(0, 10]` are treated as missing under an explicit passenger-car sanity
rule; training-only imputation handles them. No suspicious value is silently
rescaled.

## Initial measured results

| Model | Validation MAE (dataset price units) |
| --- | ---: |
| Median benchmark | 12,347.47 |
| Linear Regression | 7,247.95 |
| Random Forest | 3,479.25 |

Random Forest was selected using validation MAE. Its frozen final evaluation on
625 test cars gave **MAE 3,009.87**, **RMSE 10,676.61**, and **R-squared 0.8078**,
with no nonpositive predictions. Both preprocessors produce 294 numerical
features. These are historical-dataset results, not current-market guarantees or
a percentage of correctly predicted prices. No test-based tuning was performed.

## Outputs

```text
data\raw\cars.csv
data\processed\cars_cleaned.csv
data\processed\train.csv
data\processed\validation.csv
data\processed\test.csv
models\preprocessing\
models\candidates\
models\price_pipeline.joblib
reports\eda\
reports\training\
reports\evaluation\
```

These folders contain only the current dataset's artifacts and are Git-ignored.
Source code and documentation can be published without bundling these files.

## Predict a new car

Run Python from the project root using the project environment:

```python
import joblib
import pandas as pd

car = pd.DataFrame([{
    "brand": "BMW",
    "model": "320",
    "body": "sedan",
    "year": 2008,
    "mileage": 150,
    "engine_volume": 2.0,
    "fuel": "Petrol",
    "registration": "yes",
}])

pipeline = joblib.load(r"models\price_pipeline.joblib")
price = pipeline.predict(car)[0]
print(f"Historical estimate: ${price:,.0f}")
```

The complete pipeline handles preprocessing internally. Do not separately
preprocess inputs before calling its `predict()`. Only load trusted joblib files.

## Run the Streamlit app

After dataset setup, training, and installing the current requirements:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit (normally `http://127.0.0.1:8501`).
Select a brand, its model, and the remaining car details, then click **Predict
price**. Changing brand updates the model choices. Manufacturing year is limited
to the historical training range; mileage stays in native dataset units.

The app caches the trusted complete model and training inputs. Choices and
numeric defaults come only from `data\processed\train.csv`, never from
validation/test rows. It passes raw features directly to the saved pipeline and
does not fit anything. Updated artifact timestamps invalidate the cache.
Missing local artifacts produce setup guidance instead of a prediction.

Historical-data, currency, and mileage warnings are displayed in the app.
No data upload, automatic download, or INR conversion is performed.

## Limitations

- Dollar/USD labeling is a display convention; original currency provenance
  has not been independently established. No INR conversion is applied.
- Mileage stays in the source's native units. Its kilometers/miles multiplier has
  not been verified; do not treat the value as kilometers driven.
- Listing dates, market location, and verified transaction dates are unavailable.
  Manufacturing year is not a listing year; no car age is invented.
- This is not a current Hyderabad valuation tool or a guaranteed sale-price estimate.
- R-squared is not a percentage of correctly predicted prices.
- Compare metrics within the same dataset and currency.
- Fit preprocessing on training data only; select using validation, and do not tune
  against the test set after evaluating it.

See `docs\implementation.md` for the implementation stages,
`docs\ml_pipeline.md` for explanations of fitted objects and pipelines,
and `docs\project_guide.md` for app operation, results, and next steps.
See `docs\file_guide.md` for a brief explanation of every project file.
