# Used-Car Price Estimator: Complete Implementation Flow

## Project goal

Build a web app where a user enters car details and receives an estimated resale price.

- **ML task:** Supervised regression.
- **Models:** Linear Regression and Random Forest Regression.
- **Baseline:** A model that always predicts the training-set median price.
- **Interface:** Streamlit.
- **Scope:** One country, one currency, and one dataset for the first version.

No neural network is required.

## Data-readiness status for everyday use

The intended deployment market is Hyderabad, India, using free public data.
The existing CarDekho dataset is a historical educational prototype, **not an
approved source for current Hyderabad price estimates**. Cleaning, EDA, and
group-aware splitting are implemented, but production-oriented model training
should wait for a suitable replacement source.

The project will continue with the existing dataset as a **historical
listing-price prediction demo**, following the decision to retain it. The data
search is not blocking educational preprocessing or model training. This does not
make the dataset suitable for current Hyderabad valuations; the deployed demo
must state that limitation.

The current CSV has manufacturing years, not listing or price-observation dates.
No listing year has been assumed. A manufacturing-year validation limit is not
evidence of when a price was recorded. Random held-out evaluation cannot establish
accuracy on today's market.

A replacement must have:

- Verified Hyderabad coverage and INR asking prices.
- A price-observation timestamp for each record, or a documented recent collection
  window. Upload dates, registration dates, and manufacturing years do not qualify.
- Vehicle details and preferably stable listing IDs for deduplication.
- Permission or a license permitting the intended collection and use.
- Enough representative records to evaluate performance; freshness alone does not
  establish accuracy.
- A feasible refresh process and evaluation on newer observations.

Source checks performed on 27 December 2026:

- [Cars24 Kaggle dataset](https://www.kaggle.com/datasets/sukhmansaran/used-cars-prices-cars-24):
  the actual CSV includes location, prices, and manufacturing year but no
  price-observation date. Not approved as a replacement.
- [Zenodo used-car dataset](https://zenodo.org/records/19394818):
  its README documents listing dates but does not establish Hyderabad coverage,
  current Indian prices, or original-source reuse permissions. Not approved.
- [IEEE DataPort candidate](https://ieee-dataport.org/documents/car-price-prediction-dataset):
  the public description does not verify a collection period or Hyderabad coverage;
  dataset-file access requires login. Not approved.
- [Cars24 website terms](https://www.cars24.com/terms-and-conditions/):
  section 6 prohibits automated access without prior written permission. Do not
  implement an unauthorized scraper.

No suitable free replacement has been verified yet. The existing source and
derived files remain unchanged; their presence does not mean the everyday-use
data requirement is satisfied. Do not invent dates or adjust historical prices
using an arbitrary inflation factor.

## 1. Define the inputs and target

For example, estimate Indian used-car prices in INR using:

| Input | Example |
| --- | --- |
| Brand | Maruti |
| Model | Swift |
| Manufacturing year | 2019 |
| Kilometers driven | 45,000 |
| Fuel type | Petrol |
| Transmission | Manual |
| Previous owners | 1 |
| Location, if available | Hyderabad |

The target is the vehicle's price. If the dataset contains advertised prices, call the output an **estimated listing price**, not a guaranteed sale price.

Only support inputs available in the chosen dataset.

## 2. Set up the technology stack

| Purpose | Technology |
| --- | --- |
| Language | Python |
| Data processing | pandas, NumPy |
| Visualization | matplotlib, seaborn |
| Preprocessing and models | scikit-learn |
| Model persistence | joblib |
| Web interface | Streamlit |
| Testing | pytest |
| Version control | Git and GitHub |

Streamlit can call the saved model directly. FastAPI and a database are not necessary for version one.

Suggested project structure:

```text
used-car-estimator\
    data\
        raw\
    notebooks\
        exploration.ipynb
    src\
        preprocessing.py
        train.py
        predict.py
    models\
        price_pipeline.joblib
    tests\
        test_prediction.py
    app.py
    requirements.txt
    README.md
    .gitignore
```

Record dependencies in `requirements.txt`. Keep virtual environments and temporary files out of version control. Follow the dataset license when deciding whether to publish data.

**Deliverable:** An organized project with a reproducible Python environment.

## 3. Choose and explore a dataset

Find a public used-car dataset on Kaggle or another public dataset provider.

Check that:

- Its license permits your intended use.
- Prices and mileage have clear units.
- Its country and currency match the app.
- It contains the required features.
- It has sufficient examples across the brands you intend to support.
- A listing date or collection period is documented where possible.

Explore:

- Number of rows and columns.
- Missing values and duplicate records.
- Price and mileage distributions.
- Brand and model frequencies.
- Relationships between price, age, and mileage.

**Deliverable:** An exploration notebook explaining the data and its limitations.

### Run the implemented exploratory analysis

After cleaning, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.explore_data
.\.venv\Scripts\python.exe -m pytest
```

This project uses a repeatable script instead of a notebook for the initial EDA.
It reads `data\processed\cars_cleaned.csv` without modifying it and writes:

- `reports\eda\summary.json`: numeric statistics, percentiles, missing values,
  category counts and medians, rare car-name counts, and numeric correlations.
- `reports\eda\numeric_overview.png`: price and mileage distributions, median
  price by manufacturing year, and mileage versus price.
- `reports\eda\category_counts.png`: fuel, seller type, transmission, and owner
  representation.

Price plots use logarithmic axes where indicated; the saved prices are unchanged.
Group medians and correlations are descriptive associations, not causal effects.
Identical input features with different prices are flagged as possible relistings,
but they may represent different cars. No records are removed by EDA.

No car-age feature is created because listing dates are unavailable. No model is
trained and no imputation or scaling is fitted. The next implementation stage is
a reproducible train/validation/test split. Do not use the future test set for
model tuning or choose outlier-removal thresholds from full-dataset statistics.

## 4. Clean and validate the data

Implement repeatable cleaning logic rather than manually editing the CSV.

1. Convert price and mileage to numeric values with consistent units.
2. Standardize categorical labels, such as `Petrol`, `petrol`, and `PETROL`.
3. Remove rows with missing target prices.
4. Identify invalid records, including negative mileage, nonpositive prices, and manufacturing years after the listing date.
5. Remove exact duplicate listings.
6. Exclude fields unavailable at prediction time, such as a final negotiated sale amount.

Do not remove expensive vehicles just because they are statistical outliers. They may be valid records.

Keep deterministic cleaning separate from learned preprocessing. Any data-derived thresholds must be learned from training data only.

**Deliverable:** A reusable cleaning and validation step.

### Run the implemented cleaning step

From `D:\Hansika\Project2`, use a project-local environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.clean_data
.\.venv\Scripts\python.exe -m pytest
```

Input: `data\raw\CAR DETAILS FROM CAR DEKHO.csv`.

Outputs:

- `data\processed\cars_cleaned.csv`
- `data\processed\cleaning_report.json`

The script preserves the raw file, normalizes whitespace and categorical labels,
converts numeric fields, removes invalid records, and removes duplicates after
normalization. Missing prices are rejected; missing input features remain
unimputed until training. Valid expensive cars and high-mileage cars are retained.

Manufacturing years must be whole numbers from 1886 through the current year.
Use `--max-year` to supply a documented historical cutoff if one becomes available.
The dataset has no listing date, so this is only a sanity check. No car-age feature
is calculated. Brand/model extraction is deferred to feature preparation.

The report's invalid-reason counts can overlap; the number of removed invalid rows
counts each row once. Duplicate removal cannot identify repeated listings with
different details when no unique vehicle identifier is available.

## 5. Split the dataset

Use separate training, validation, and test sets. A reasonable starting split is:

| Split | Proportion | Purpose |
| --- | --- | --- |
| Training | 70% | Learn preprocessing and model parameters |
| Validation | 15% | Compare models and tune settings |
| Test | 15% | Evaluate the selected model once |

If listing dates are available, prefer older listings for training and newer listings for validation and testing.

Keep repeated listings of the same vehicle in the same split when vehicle identifiers are available. Otherwise, inspect likely duplicate listings and document the limitation.

Use a fixed random seed when random splitting is appropriate.

**Important:** Do not fit imputers, encoders, scalers, or models on validation or test data.

**Deliverable:** Reproducible splits without known vehicle-level leakage.

### Run the implemented group-aware split

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.split_data
.\.venv\Scripts\python.exe -m pytest
```

The script reads `data\processed\cars_cleaned.csv` and writes:

- `data\processed\train.csv`
- `data\processed\validation.csv`
- `data\processed\test.csv`
- `data\processed\split_report.json`

Rows matching on all seven input columns are kept in the same split, including
rows with missing feature values. `selling_price` is excluded from grouping.
Two `GroupShuffleSplit` operations assign approximately 70% of groups to training
and split the remaining groups equally between validation and test, using seed
42. Integer group counts and unequal group sizes can change the row percentages.

The script verifies that every row is assigned once and that no feature group
crosses splits. The report records row/group counts, overlap checks, the seed,
and a SHA-256 fingerprint of the source CSV. Re-running with the same source
ordering and seed reproduces the CSV files. It does not modify the cleaned input.

The grouping is conservative: matching details can represent different cars.
It cannot detect repeated vehicles whose details changed. This is not a
time-based split, and rare categories may be absent from some sets. Preprocessing
and model training remain separate steps; never tune against the test set.

## 6. Build a preprocessing pipeline

Use scikit-learn's `ColumnTransformer` and `Pipeline`.

| Feature type | Processing |
| --- | --- |
| Numeric: mileage, age, owners | Fill missing values with training-set medians |
| Categorical: brand, model, fuel, transmission | Fill missing values and one-hot encode |
| Numeric inputs for Linear Regression | Standardize |

A useful derived feature is:

```text
Car age = listing year - manufacturing year
```

For historical data, do not calculate training ages using today's year. If listing dates are unavailable, use the documented collection year or retain manufacturing year directly and explain the limitation.

Apply the same feature logic during training and prediction. For a current estimate, use the current prediction year and warn that a model trained on old listings may not reflect today's market.

Configure the categorical encoder to tolerate unseen values, for example with `handle_unknown="ignore"`. Warn users when their car model was not represented in training.

**Deliverable:** A pipeline accepting raw car details and producing a price.

### Run the implemented training-only preprocessing

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m pytest
```

The script reads the existing split CSV files. It fits preprocessing on training
inputs only, then transforms validation and test inputs without refitting:

| Inputs | Implemented preprocessing |
| --- | --- |
| Manufacturing year and kilometers driven | Training-set median imputation |
| Full car name, fuel, seller type, transmission, owner | Constant missing-value token and one-hot encoding |
| Numeric features for Linear Regression | Standardization after imputation |
| Numeric features for Random Forest | No scaling |

The target `selling_price` is kept separate and unchanged. Unknown categorical
values are represented by zeros in the corresponding one-hot block. Entirely
missing numeric training columns are rejected because a median cannot be learned.
No listing year, car age, location, or parsed brand/model feature is invented.

Outputs are stored in `models\preprocessing\`:

- `linear_regression.joblib`: fitted scaled preprocessing.
- `random_forest.joblib`: fitted unscaled preprocessing.
- `preprocessing_report.json`: source fingerprints, library versions, training
  medians, feature names, and transformed dimensions for each split.

These are preprocessing artifacts, not trained price-prediction models. The next
step is fitting the median baseline, Linear Regression, and Random Forest on
training data and comparing validation metrics. Load only trusted joblib files.

## 7. Train and compare models

Train the following candidates:

| Model | Purpose |
| --- | --- |
| `DummyRegressor(strategy="median")` | Minimum performance baseline |
| `LinearRegression` | Simple, interpretable regression |
| `RandomForestRegressor` | Learn nonlinear patterns and feature interactions |

Use the same splits for every candidate. Compare validation metrics before selecting a model.

Start Random Forest with default settings, then explore a small selection of:

```text
n_estimators
max_depth
min_samples_leaf
```

Do not assume Random Forest will win. Choose the model based on measured validation performance and practical complexity.

**Deliverable:** A model-comparison table with actual results.

## 8. Evaluate the selected model

Use:

- **MAE:** Average absolute error in the original currency.
- **RMSE:** Gives larger errors more weight.
- **R-squared:** Additional context about explained variation.

For example, an MAE of INR 60,000 means predictions differ from listed prices by INR 60,000 on average. It does not guarantee that each prediction is within that amount.

Inspect errors by:

- Low-price versus premium vehicles.
- Common versus rare models.
- Older versus newer vehicles.
- Low versus high mileage.

Plot predicted versus actual prices and examine the largest errors.

If training on log-transformed prices, convert predictions back before calculating currency-based metrics.

Evaluate the selected pipeline on the held-out test set without further tuning against that set. Save the evaluated pipeline for the initial app so its reported metrics correspond to the deployed artifact.

**Deliverable:** Final test metrics, error plots, and documented weak spots.

## 9. Save the complete pipeline

Save preprocessing and the model together using joblib:

```text
models\price_pipeline.joblib
```

Record:

- Input columns, types, and units.
- Supported categories and training-data ranges.
- Dataset source and collection period.
- Training settings and random seed.
- Evaluation metrics.
- Library versions.

Load only trusted joblib artifacts; loading an untrusted artifact can execute code.

**Deliverable:** A saved pipeline and reproducible training instructions.

## 10. Build the Streamlit app

The app should:

1. Display a form for car details.
2. Filter model choices based on the selected brand.
3. Validate year, mileage, and required fields.
4. Load the saved pipeline once using Streamlit resource caching.
5. Predict when the user clicks **Estimate Price**.
6. Display the estimated listing price and relevant warnings.

Example output:

```text
Estimated listing price: INR 5,40,000

This estimate is based on historical listings.
Condition, service history, and local demand may affect the price.
```

Warn when inputs are outside the training-data range. Do not display an invented confidence percentage.

Add prediction intervals only if you implement and validate an uncertainty-estimation method. A single MAE value is not a prediction interval.

**Deliverable:** A usable local web app.

## 11. Test the implementation

Add focused tests covering:

- A representative valid input produces a finite, positive estimate.
- Negative mileage and invalid years are rejected.
- Unknown categorical values do not crash the pipeline.
- Saving and reloading the pipeline preserves predictions.
- Training and application inputs use the same schema.
- Out-of-range inputs trigger the intended warning.

If the chosen model produces a nonpositive or nonfinite prediction, show an appropriate failure message rather than presenting it as a valid price.

Run the test suite and manually try typical cars, rare models, and boundary inputs.

Once the corresponding files are implemented, the commands should be:

```powershell
python -m pip install -r requirements.txt
python -m src.train
python -m pytest
python -m streamlit run app.py
```

The training entry point should clearly document the expected raw dataset filename and location.

**Deliverable:** Passing focused tests and a manually verified prediction flow.

## 12. Deploy and document

Deploy using Streamlit Community Cloud, subject to its current availability, artifact constraints, and resource limits.

Verify that the deployed app loads the model and successfully predicts a representative car.

Include the following in `README.md`:

- Problem statement and supported market.
- Dataset source, license, and collection period.
- Environment setup and expected dataset schema.
- Training, testing, and app commands.
- Model comparison and actual test results.
- Screenshots and a working demo link.
- Limitations, including outdated prices, rare models, and missing condition information.

Use measured results in your resume rather than invented improvements.

**Deliverable:** A working deployment and a clear public project repository.

## End-to-end flow

```text
Public dataset
    -> Data exploration
    -> Cleaning and validation
    -> Train / validation / test split
    -> Preprocessing pipelines
    -> Baseline + regression models
    -> Validation-based model selection
    -> Final test evaluation
    -> Save complete pipeline
    -> Streamlit input form
    -> Input validation
    -> Price prediction
    -> Testing and deployment
```

## Suggested timeline

Assuming basic Python knowledge and approximately 1-2 hours per day:

| Phase | Estimated time |
| --- | --- |
| Dataset selection, exploration, and cleaning | 2-3 days |
| Preprocessing and baseline training | 2-3 days |
| Random Forest comparison and evaluation | 2-3 days |
| Streamlit interface | 2-3 days |
| Testing, deployment, and documentation | 3-4 days |

Plan for roughly 2-3 weeks, or longer if learning the tools alongside implementation.

## Version-one completion checklist

- [ ] A licensed dataset with documented units and collection period.
- [ ] Reproducible cleaning and leakage-aware data splitting.
- [ ] Baseline, Linear Regression, and Random Forest comparison.
- [ ] Honest held-out test metrics and error analysis.
- [ ] Saved preprocessing and model pipeline.
- [ ] Streamlit app with input validation and limitations.
- [ ] Passing focused tests.
- [ ] Verified deployment.
- [ ] README with reproducible instructions and measured results.

Finish this version before adding a backend API, database, neural networks, or advanced explanations.
