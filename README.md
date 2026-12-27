# Used-Car Price Prediction

An end-to-end machine-learning application for estimating historical used-car
listing prices. The project combines reproducible data preparation, regression
model comparison, held-out evaluation, and an interactive Streamlit interface.

**Selected model:** Random Forest | **Test R-squared:** 0.8078 |
**Test MAPE:** 18.65% | **Automated tests:** 78 passing

## Project highlights

- Built a modular workflow from raw CSV to a reusable prediction pipeline.
- Used group-aware splitting to keep matching car details out of different
  train, validation, and test partitions.
- Fitted imputation, categorical encoding, and linear-model scaling on training
  inputs only, preventing preprocessing leakage.
- Compared Linear Regression and Random Forest against a median-price benchmark;
  selected the model using validation MAE rather than test performance.
- Developed a Streamlit app with brand-filtered model choices, input validation,
  cached model loading, and prediction without retraining.
- Tested data integrity, serialization, evaluation provenance, and application
  behavior with pytest and Streamlit AppTest.

## Tech stack

**Python, pandas, NumPy, scikit-learn, matplotlib, joblib, Streamlit, pytest**

## Data and methodology

The dataset contains **4,345 historical listings**. Cleaning removed 172 rows
with missing prices and 50 normalized duplicates, leaving **4,123 rows**.

Model inputs are brand, model, body type, manufacturing year, mileage,
engine volume, fuel type, and registration. Price is the regression target.
The combined car name is used for grouping and reporting, not as an additional
encoded input.

| Partition | Rows | Purpose |
| --- | ---: | --- |
| Training | 2,883 | Fit preprocessing and regressors |
| Validation | 615 | Compare and select candidates |
| Test | 625 | Evaluate the frozen selected model |

Numeric missing values use training medians; categorical inputs use one-hot
encoding. Linear Regression additionally uses numeric standardization.
Both preprocessing variants produce 294 features.

Expensive listings are retained. Engine volumes outside `(0, 10]` are treated
as missing under a passenger-car sanity assumption, not silently rescaled.
No hyperparameter search, log-target transformation, or test-based tuning was
performed.

## Results

### Model selection

| Model | Validation MAE |
| --- | ---: |
| Training-median benchmark | 12,347.47 |
| Linear Regression | 7,247.95 |
| **Random Forest** | **3,479.25** |

### Held-out Random Forest evaluation

| Metric | Result |
| --- | ---: |
| R-squared | **0.8078** |
| Mean absolute error (MAE) | 3,009.87 |
| Root mean squared error (RMSE) | 10,676.61 |
| Mean absolute percentage error (MAPE) | **18.65%** |
| Median absolute percentage error | 11.29% |

Price errors are in the dataset's native price units. Dollar labeling in the
app is a display convention; original currency provenance remains unverified.
**R-squared is not prediction accuracy**, and `100% - MAPE` is not an accuracy
score. Individual errors can be much larger than the averages above.

## Architecture

```text
Training:   Raw CSV -> Cleaning / EDA -> Group-aware split
            -> Training-only preprocessing -> Candidate models
            -> Validation selection -> Frozen test evaluation -> Saved pipeline

Prediction: Streamlit form -> Validated raw inputs -> Saved complete pipeline
            -> Historical price estimate
```

The saved pipeline includes preprocessing and the regressor. The app passes raw
inputs directly to `predict()` and does not fit a model during inference.
Dropdown choices and numeric defaults come from training data only.

## Run locally

Commands below use PowerShell and run from the repository root.

### 1. Set up the environment and dataset

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Path data\raw -Force
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/subha996/Used-Car-Price-Prediction/main/data/Car_Raw_Data.csv' -OutFile data\raw\cars.csv
```

### 2. Generate local artifacts

Run each stage in order and stop if a command fails.

```powershell
.\.venv\Scripts\python.exe -m src.clean_data
.\.venv\Scripts\python.exe -m src.explore_data
.\.venv\Scripts\python.exe -m src.split_data
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
```

### 3. Test and launch

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`, select a brand/model, enter car details, and click
**Predict price**. After artifacts have been generated, only the app command
is needed for subsequent use.

The app limits manufacturing year to the historical training range and labels
mileage in native dataset units. Missing artifacts display setup guidance.
Only load trusted joblib files.

## Repository structure

```text
app.py                  Streamlit entry point
src\
    app.py              Interface and inference validation
    dataset_schema.py   Input schema and artifact paths
    dataset_cleaning.py Dataset-specific normalization
    clean_data.py       Cleaning command
    explore_data.py     Descriptive analysis and plots
    split_data.py       Group-aware partitioning
    preprocessing.py    Fitted feature-processing pipelines
    train.py            Training and validation selection
    evaluate.py         Held-out evaluation and diagnostics
tests\                  Unit, CLI, serialization, and interface tests
requirements.txt        Dependencies
.gitignore              Local artifact and environment exclusions
```

Generated data lives in `data\`, fitted objects in `models\`, and analysis
outputs in `reports\`. These directories are local-only and are not bundled
with the repository.

## Data source and limitations

Dataset source:
[Subhabrata Nath's Used-Car-Price-Prediction repository](https://github.com/subha996/Used-Car-Price-Prediction).
Source attribution is retained; the model results above are from this project's
own evaluation workflow.

No redistribution license was found in the source repository. Public access is
not permission to redistribute. The download command supports local study;
clarify permissions before publishing data, derived artifacts, or a hosted
application that includes them.

Mileage units and their physical conversion are unverified. Listing dates,
market location, and verified transaction dates are unavailable. Manufacturing
year is not listing year. This is a **historical educational prototype**, not
a current Hyderabad valuation tool or a guaranteed sale-price estimate.
Public deployment has not been implemented.

## Resume summary

- Built an end-to-end used-car price prediction application using Python,
  scikit-learn, and Streamlit, with group-aware splits and training-only
  preprocessing across 4,123 cleaned listings.
- Evaluated a validation-selected Random Forest on 625 held-out cars, achieving
  R-squared 0.8078 and MAPE 18.65%; implemented 78 automated tests covering data
  integrity, model reload, and application behavior.
