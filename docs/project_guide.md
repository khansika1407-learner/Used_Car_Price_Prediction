# Used-Car Price Prediction: How the Project Works

## 1. Current position

The project has completed data preparation, model training, final evaluation,
and the local Streamlit application. The active dataset is available in
Subhabrata Nath's used-car dataset repository.

The selected model is **Random Forest regression**, saved together with its
preprocessing. This is a historical educational price estimator, not a current
Hyderabad valuation service.

| Stage | Status |
| --- | --- |
| Dataset selection and download | Complete |
| Cleaning and exploratory data analysis | Complete |
| Group-aware train/validation/test split | Complete |
| Training-only preprocessing | Complete |
| Linear Regression and Random Forest comparison | Complete |
| Final evaluation and saved model | Complete |
| Streamlit interface and prediction testing | Complete |
| Working documentation | This guide |
| Public deployment | Not implemented |

## 2. Technology stack

| Technology | Role |
| --- | --- |
| Python | Data processing, model training, and application code |
| pandas and NumPy | Tables, numerical operations, and input validation |
| matplotlib | Exploratory and evaluation plots |
| scikit-learn | Splitting, preprocessing, regression, and metrics |
| joblib | Saving and loading fitted Python objects |
| Streamlit | Interactive browser interface |
| pytest and Streamlit AppTest | Automated workflow and interface tests |
| Git and GitHub | Version control and project presentation |

We are using supervised **regression** because the target is a numerical price.
We are not using classification or neural networks.

## 3. Dataset and inputs

Source repository:
<https://github.com/subha996/Used-Car-Price-Prediction>

Raw file: `data\raw\cars.csv`

| Input | Type |
| --- | --- |
| Brand | Categorical |
| Model | Categorical |
| Body type | Categorical |
| Manufacturing year | Numeric |
| Mileage | Numeric, in native dataset units |
| Engine volume | Numeric, in source units |
| Fuel type | Categorical |
| Registration | Categorical |

The target is `selling_price`. A combined car `name` is derived for reports and
grouping, but is not redundantly encoded as another model input.

The raw dataset has **4,345 rows**. Cleaning removed **172 missing-price rows**
and **50 normalized duplicates**, leaving **4,123 rows**.

Previous dataset inputs, models, reports, and historical documentation have
been removed. Only the current used-car workflow remains.

## 4. Offline workflow: building the model

```text
Raw used-car CSV
    -> Cleaning
    -> Exploratory analysis
    -> Group-aware train/validation/test split
    -> Fit preprocessing on training inputs only
    -> Train candidate regressors
    -> Select the candidate with lower validation MAE
    -> Evaluate the frozen selected model on test data
    -> Save the complete pipeline and reports
```

### Cleaning

`src\clean_data.py` delegates dataset-specific work to `src\dataset_cleaning.py`.
It normalizes labels and whitespace, validates numeric fields, removes invalid
records and duplicates, and retains expensive cars.

Missing input features remain available for later imputation. Engine volumes
outside `(0, 10]` are treated as missing under a passenger-car sanity assumption;
we do not guess a decimal correction. Mileage is not silently converted.

### Exploratory analysis

`src\explore_data.py` generates descriptive statistics and plots. It helps us
understand distributions, missing values, categories, and unusual prices.
It does not alter the data or train a model.

### Splitting

`src\split_data.py` keeps matching car-detail groups together, so those groups
cannot appear in multiple partitions. Prices do not determine group assignment.

| Partition | Rows | Purpose |
| --- | ---: | --- |
| Training | 2,883 | Learn preprocessing rules and model parameters |
| Validation | 615 | Compare candidates and select a model |
| Test | 625 | Evaluate the frozen selected model |

The intended ratio is approximately 70/15/15. Actual row counts differ slightly
because groups have different sizes.

### Preprocessing

`src\preprocessing.py` builds two fitted preprocessing variants:

- Numeric missing values use training medians.
- Categorical missing values use a fixed missing token.
- One-hot encoding turns categorical values into numerical features.
- Linear Regression additionally uses numeric standardization.

Both variants produce **294 features** for the current training dataset.
Validation, test, and future inputs reuse the learned rules; they do not fit new
imputers, encoders, or scalers.

### Training and selection

`src\train.py` trains **Linear Regression** and **Random Forest**. A constant
training-median prediction provides a benchmark.

| Model | Validation MAE, dataset price units |
| --- | ---: |
| Median benchmark | 12,347.47 |
| Linear Regression | 7,247.95 |
| Random Forest | 3,479.25 |

Random Forest was selected because it had lower validation MAE. It combines
predictions from multiple decision trees and can learn nonlinear relationships.
No hyperparameter search or log-price transformation has been added.

### Final evaluation

`src\evaluate.py` evaluates the frozen model without fitting or selecting
anything using the test set.

| Metric | Result on 625 test cars |
| --- | ---: |
| MAE | 3,009.87 dataset price units |
| RMSE | 10,676.61 dataset price units |
| R-squared | 0.8078 |
| Nonpositive predictions | 0 |

**MAE** means the average absolute price error is about 3,010 dataset price units.
**RMSE** penalizes large errors more strongly; its higher value shows that some
cars have much larger errors. **R-squared is not 80.8% prediction accuracy**:
it describes approximately 80.8% of the variation in test prices explained
relative to the mean-price reference.

Mean absolute percentage error on the same 625 saved test predictions is
**18.65%**; median absolute percentage error is **11.29%**.
**72.64%** of predictions are within 20% of the actual price.
Do not interpret one minus percentage error as prediction accuracy.

## 5. Saved files: code versus learned objects

| File or folder | What it contains |
| --- | --- |
| `src\dataset_schema.py` | Dataset columns and active artifact paths |
| `src\preprocessing.py` | Instructions for building and fitting preprocessing |
| `models\preprocessing\` | Saved fitted preprocessing objects |
| `src\train.py` | Instructions for training and selecting models |
| `models\candidates\` | Saved candidate prediction pipelines |
| `models\price_pipeline.joblib` | Selected complete prediction pipeline |
| `reports\training\` | Model comparison and training metadata |
| `reports\evaluation\` | Test metrics, predictions, errors, and plots |

A `.py` file contains instructions. A `.joblib` file stores a fitted object and
its learned state. A standalone preprocessor cannot predict prices; the
selected complete pipeline contains both preprocessing and the regressor.

Only load trusted joblib files.

## 6. Online workflow: how the app predicts

`app.py` launches the interface implemented in `src\app.py`.

```text
User opens the Streamlit app
    -> Load the saved complete pipeline and training input table
    -> Select brand and a model belonging to that brand
    -> Enter remaining car details
    -> Click Predict price
    -> Validate details and create a one-row raw DataFrame
    -> pipeline.predict(raw_inputs)
    -> Saved preprocessing transforms the inputs
    -> Saved Random Forest produces a price
    -> Display the historical estimate and limitations
```

The app does **not** retrain when someone clicks the prediction button.
Preprocessing is already inside the saved pipeline, so it must not be applied
separately before calling `predict()`.

The model and training inputs are cached. Artifact timestamps and sizes are
used to invalidate the cache when local files change.

Dropdown choices and numeric defaults come only from `train.csv`, not validation
or test data. Manufacturing year is restricted to the observed training range
of **1969-2016**. Mileage is nonnegative and capped at the training maximum.
Engine volume uses the same sanity range as preparation. Invalid or nonpositive
predictions produce an error rather than being silently clipped.

Changing brand refreshes the available models. Brand/model filtering prevents
unseen brand/model pairs, but other combinations may still be rare.

## 7. Run and test

Run commands from `D:\Hansika\Project2`.
For first-time environment and dataset setup, follow `README.md`.

To reproduce the offline workflow, run each stage in order and stop on failure:

```powershell
.\.venv\Scripts\python.exe -m src.clean_data
.\.venv\Scripts\python.exe -m src.explore_data
.\.venv\Scripts\python.exe -m src.split_data
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m pytest -q
```

Once artifacts exist, only the application command is needed to use the model:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open <http://127.0.0.1:8501>, or the local URL printed by Streamlit.
If the app is already running, use that instance rather than starting another
on the same port. Stop a foreground server with `Ctrl+C` in its terminal.

The last full automated run passed **78 tests**. Checks include split isolation,
training-only preprocessing, cross-process model reload, input validation,
brand-filtered dropdowns, missing-artifact guidance, and interface predictions.
The actual saved model was also tested through the app and browser, and its
bytes remained unchanged.

## 8. Important limitations

- Dollar labeling is a display convention. Original currency
  provenance has not been independently verified; no INR conversion is applied.
- Mileage units and any kilometers/miles multiplier remain unverified.
- Listing dates and market location are unavailable. Manufacturing year is not
  listing year, and no current car-age feature has been invented.
- A single prediction can be far from the true price, especially for expensive
  or poorly represented cars. Average error is not a confidence interval.
- No redistribution license was found in the source repository. Public access
  does not grant permission to redistribute its data.
- Tutorial data, models, and derived reports are Git-ignored and local-only.
  Resolve permissions before publishing them or deploying a public app with them.

## 9. Next step: prepare a portfolio-ready release

The immediate next step is **manual app review and GitHub presentation**, not
another automatic training run.

1. Try several brands and models, change inputs, and check that the app is clear
   and behaves as expected. Do not interpret an arbitrary estimate as a verified
   market price or use these trials to tune against the inspected test set.
2. Prepare a concise project demonstration and explain the regression task,
   leakage prevention, model comparison, results, and limitations. Check source
   permissions before sharing data-derived screenshots or predictions.
3. Review and commit/push the intended code and documentation when requested.
   Keep source data and derived artifacts excluded unless redistribution is authorized.
4. Resolve dataset permissions, currency, and mileage provenance before planning
   public deployment. If permission cannot be established, use a clearly licensed
   dataset for a public demo and retrain accordingly.

Public deployment comes after that permission check. Optional model improvement
is a separate future task: use training-only group-aware cross-validation and
validation data, not the already-inspected final test set. Neither deployment
nor additional tuning has been performed by writing this guide.
