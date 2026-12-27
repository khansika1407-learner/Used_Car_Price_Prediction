# Implementation Flow

## Current workflow

This project uses the raw dataset available in Subhabrata Nath's
[dataset repository](https://github.com/subha996/Used-Car-Price-Prediction).
Only the current dataset, models, and reports are retained locally.

| Stage | Implementation |
| --- | --- |
| Cleaning | Normalize fields, reject invalid records, remove duplicates, retain expensive cars |
| Exploration | Describe distributions, missing values, and categories without altering data |
| Splitting | Keep matching car-detail groups in one train/validation/test partition |
| Preprocessing | Learn imputation, one-hot encoding, and linear-model scaling on training only |
| Training | Compare Linear Regression and Random Forest with a median-price benchmark |
| Evaluation | Score the frozen selected pipeline on held-out test cars |
| Application | Streamlit form with brand-filtered models and saved-pipeline prediction |

## Paths

```text
data\raw\cars.csv
data\processed\
models\preprocessing\
models\candidates\
models\price_pipeline.joblib
reports\eda\
reports\training\
reports\evaluation\
```

Dataset inputs are brand, model, body, manufacturing year, native mileage,
engine volume, fuel, and registration. Price is the regression target.
The derived car name is for grouping and reports, not an additional input.

## Run from the project root

Follow `README.md` for first-time environment and dataset setup.
Run each stage in order and stop on failure:

```powershell
.\.venv\Scripts\python.exe -m src.clean_data
.\.venv\Scripts\python.exe -m src.explore_data
.\.venv\Scripts\python.exe -m src.split_data
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m pytest -q
```

After artifacts exist, run only the app to predict:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

The app passes raw inputs to the complete saved pipeline. It never retrains
when the user clicks **Predict price**.

## Recorded results

- Raw rows: 4,345; cleaned rows: 4,123.
- Removed: 172 missing-price rows and 50 normalized duplicates.
- Splits: 2,883 training, 615 validation, and 625 test rows.
- Encoded features: 294 for each candidate.
- Selected model: Random Forest, by validation MAE of 3,479.25.
- Test MAE: 3,009.87; RMSE: 10,676.61; R-squared: 0.8078.
- Test mean absolute percentage error: 18.65%.

Prices use a dollar display convention with unverified currency provenance. R-squared is not prediction
accuracy, and percentage error is not its complement.

## Publication and limitations

`data\`, `models\`, and `reports\` are Git-ignored because dataset redistribution
permission has not been established. Renaming files does not change permissions.
Publish source code and documentation separately from these local artifacts.

Mileage conversion and original currency provenance remain unverified.
Listing dates and market location are unavailable. This is a historical
educational demo, not a current Hyderabad valuation tool.

See `docs\project_guide.md` for the full explanation and
`docs\ml_pipeline.md` for fitted-object concepts.
