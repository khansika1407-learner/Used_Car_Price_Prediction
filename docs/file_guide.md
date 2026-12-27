# Brief Guide to Every Project File

Paths below are relative to the project root. The active dataset contains
historical used-car listings. Data, models, and reports are local-only and Git-ignored.

## Root files and documentation

| File | What is inside |
| --- | --- |
| `app.py` | Entry point that launches the Streamlit interface in `src\app.py`. |
| `README.md` | Project overview, setup, commands, results, and limitations. |
| `requirements.txt` | Python dependencies and allowed version ranges. |
| `.gitignore` | Excludes the environment, caches, data, models, and reports from Git. |
| `docs\implementation.md` | Implementation stages, commands, artifact paths, and results. |
| `docs\ml_pipeline.md` | Explains preprocessing, fitted objects, joblib files, and prediction. |
| `docs\project_guide.md` | Full project workings, app usage, testing, limitations, and next steps. |
| `docs\file_guide.md` | This brief file-by-file reference. |

## Python source

| File | What is inside |
| --- | --- |
| `src\__init__.py` | Package marker with a short project description. |
| `src\app.py` | Car-detail form, brand-filtered models, cached loading, validation, and price display. |
| `src\dataset_schema.py` | Input/target columns, dataset conventions, diagnostic bands, and default paths. |
| `src\dataset_cleaning.py` | Raw-column mapping, category normalization, invalid-row handling, and cleaning counts. |
| `src\clean_data.py` | Cleaning command: reads raw CSV and saves cleaned data plus a report. |
| `src\explore_data.py` | Descriptive statistics, category summaries, and exploratory plots. |
| `src\split_data.py` | Reproducible, group-disjoint training, validation, and test splits. |
| `src\preprocessing.py` | Training-only imputation, one-hot encoding, optional scaling, and saved preprocessors. |
| `src\train.py` | Trains two candidate regressors and a median benchmark; selects by validation MAE. |
| `src\evaluate.py` | Frozen-model test predictions, error metrics, segment analysis, and diagnostic plots. |

## Dataset files

| File | What is inside |
| --- | --- |
| `data\raw\cars.csv` | Original downloaded data: 4,345 rows; brand, price, body, mileage, engine volume/type, registration, year, and model. |
| `data\processed\cars_cleaned.csv` | 4,123 cleaned rows with canonical columns and a derived car name. |
| `data\processed\cleaning_report.json` | Removed-row counts, missing values, cleaning assumptions, and source paths. |
| `data\processed\train.csv` | 2,883 rows used to learn preprocessing and train models. |
| `data\processed\validation.csv` | 615 rows used to compare candidates and select a model. |
| `data\processed\test.csv` | 625 held-out rows used for final evaluation. |
| `data\processed\split_report.json` | Split settings, row/group counts, source hash, and overlap checks. |

## Saved model files

| File | What is inside |
| --- | --- |
| `models\preprocessing\linear_regression.joblib` | Fitted imputation, encoding, and numeric scaling; no price regressor. |
| `models\preprocessing\random_forest.joblib` | Fitted imputation and encoding without scaling; no price regressor. |
| `models\preprocessing\preprocessing_report.json` | Learned feature layout, transformed dimensions, versions, and source hashes. |
| `models\candidates\linear_regression.joblib` | Complete preprocessing + trained Linear Regression pipeline. |
| `models\candidates\random_forest.joblib` | Complete preprocessing + trained Random Forest pipeline. |
| `models\candidates\median_baseline.joblib` | Complete pipeline that predicts the training-set median price. |
| `models\price_pipeline.joblib` | Selected complete Random Forest pipeline used by the app. |

These are saved learned objects, not source code. Pass raw car inputs directly
to the complete pipeline's `predict()`; do not preprocess them twice.

## Reports and plots

| File | What is inside |
| --- | --- |
| `reports\eda\summary.json` | Data distributions, missing values, categories, correlations, and caveats. |
| `reports\eda\numeric_overview.png` | Price distribution and numerical relationships with price. |
| `reports\eda\category_counts.png` | Counts for brand, body, fuel, and registration. |
| `reports\training\model_comparison.csv` | Training/validation metrics for candidates and the median benchmark. |
| `reports\training\training_report.json` | Model parameters, scores, selection decision, and artifact provenance. |
| `reports\training\validation_predictions.csv` | Actual validation prices, each model's predictions, and absolute errors. |
| `reports\evaluation\evaluation_report.json` | Final test metrics, error percentiles, segment results, and artifact hashes. |
| `reports\evaluation\test_predictions.csv` | Actual/predicted test prices, residuals, and absolute errors. |
| `reports\evaluation\segment_metrics.csv` | Errors grouped by price, year, mileage, categories, and training-name frequency. |
| `reports\evaluation\largest_errors.csv` | The 20 test cars with the largest absolute prediction errors. |
| `reports\evaluation\test_diagnostics.png` | Four-panel plot of predictions and error diagnostics. |

## Automated tests

| File | What is inside |
| --- | --- |
| `tests\test_app.py` | Dropdown filtering, form prediction, invalid inputs/outputs, and missing/wrong artifacts. |
| `tests\test_clean_data.py` | Normalization, duplicates, invalid records, missing inputs, and cleaning counts. |
| `tests\test_explore_data.py` | Summary correctness, JSON-safe missing values, invalid prices, and plot generation. |
| `tests\test_split_data.py` | Group isolation, reproducibility, row preservation, and safe CLI output. |
| `tests\test_preprocessing.py` | Training-only learned rules, unseen categories, target exclusion, and artifact reload. |
| `tests\test_train.py` | Candidate selection, no validation-based fitting, metrics, reload, and provenance checks. |
| `tests\test_evaluate.py` | No fitting during evaluation, residuals, segment coverage, and diagnostic generation. |
| `tests\test_dataset_workflow.py` | Dataset-specific cleaning/normalization and the full CLI-to-saved-prediction workflow. |

## Automatically managed folders

`.venv\` contains installed Python/dependency files, `__pycache__\` contains
compiled Python caches, `.pytest_cache\` contains test-run cache data, and
`.git\` stores version-control history. They are not files you write for the ML
workflow and are not individually listed here.

**Main flow:** raw data -> clean -> split -> fit preprocessing -> train ->
evaluate -> load the selected pipeline in the app -> predict.
