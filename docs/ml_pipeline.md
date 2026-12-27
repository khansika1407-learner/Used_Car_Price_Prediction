# Understanding Preprocessing, Training, and Saved Models

These notes explain how the used-car price project works, especially the
difference between Python code, fitted objects, and saved `.joblib` files.

**Current dataset:** the used-car dataset. Active artifacts live under
`models\`; previous dataset artifacts have been removed. The current
inputs are brand, model, body, manufacturing year, mileage, engine volume,
fuel type, and registration. Prices use a dollar display convention;
original currency provenance remains unverified.

## 1. Code versus a learned object

A Python file contains instructions. A fitted object contains the state learned
by following those instructions on training data.

| Item | Purpose |
| --- | --- |
| `src\preprocessing.py` | Code that builds and fits preprocessing objects |
| `src\train.py` | Code that trains models, compares validation results, and saves pipelines |
| `.joblib` file | A saved Python object, including its learned state |

The learned values are not automatically written into the Python source files.
They exist in memory while the program runs. Saving the object preserves them
after the program closes.

## 2. Why save preprocessing?

Consider a car with missing mileage.

The preprocessing code says:

> Replace missing mileage with the median mileage of the training cars.

Suppose the training median is **150 in the dataset's native units**. This number is illustrative, not a
claim about the actual dataset.

After fitting, the preprocessing object remembers:

> Whenever mileage is missing, use 150.

Saving the object lets us reuse that value for new inputs without reading the
training dataset and calculating it again.

The same principle applies to:

- Which categories were present during training.
- Which output column corresponds to each category.
- The order of the numerical features.
- The training means and standard deviations used for scaling.

## 3. What do `fit()` and `transform()` mean?

| Operation | Meaning |
| --- | --- |
| `fit(training_inputs)` | Learn preprocessing rules from training data |
| `transform(new_inputs)` | Apply the existing rules without learning new ones |
| `fit_transform(training_inputs)` | Learn the rules, then apply them to the training inputs |

For this project:

```text
Training inputs
    -> Fit preprocessing
    -> Transform training inputs
    -> Train regression model

New car inputs
    -> Apply saved preprocessing
    -> Use trained regression model
    -> Predicted price
```

Do not fit preprocessing on a new car or on validation/test data. That could
change the feature meanings and statistics from those the trained model expects.

## 4. Why not just run `preprocessing.py` again?

You could recreate the fitted object by running the preprocessing code on the
same original training data, with the same configuration and compatible software.
But doing this for every prediction repeats unnecessary work.

The code alone does not remember the training medians or category mappings.
A newly built preprocessor is initially unfitted.

```text
Python code = how to learn the rules
Fitted object = the rules learned from training data
.joblib file = a saved copy of that fitted object
```

Loading a saved object is not a replacement for the code. The object still uses
the relevant Python libraries and, in our project, functions from
`src\preprocessing.py`.

## 5. Why does prediction need preprocessing?

Our models were trained on numerical features, not raw text such as `Petrol`
or `sedan`.

For example:

```text
Raw inputs:
    Fuel: Petrol
    Body: sedan

Encoded inputs:
    fuel_Petrol: 1
    fuel_Diesel: 0
    body_sedan: 1
    body_crossover: 0
```

This is a simplified illustration. Our current fitted preprocessing produces 294
features, including separate brand and model categories.

Prediction must use the same feature layout as training. Otherwise, a number
could represent a different category or appear in the wrong position.

For our two candidates:

| Model | Numeric preprocessing | Categorical preprocessing |
| --- | --- | --- |
| Linear Regression | Median imputation and scaling | Missing-value handling and one-hot encoding |
| Random Forest | Median imputation, without scaling | Missing-value handling and one-hot encoding |

An unseen category does not create a new column during prediction. Its category
block is encoded as zeros using the saved encoder. This avoids a crash, but does
not guarantee an accurate estimate for that category.

## 6. What is in the `models` folder?

```text
models\
    preprocessing\
        linear_regression.joblib
        random_forest.joblib
        preprocessing_report.json
    candidates\
        linear_regression.joblib
        random_forest.joblib
        median_baseline.joblib
    price_pipeline.joblib
```

| File or folder | Contains |
| --- | --- |
| `models\preprocessing\*.joblib` | Fitted preprocessing objects, without a price-prediction model |
| `models\preprocessing\preprocessing_report.json` | Readable preprocessing details, including feature names and dimensions |
| `models\candidates\*.joblib` | Complete pipelines containing preprocessing and a trained predictor |
| `models\price_pipeline.joblib` | The selected candidate pipeline |

The preprocessing script transforms data in memory to verify compatibility.
It does not save the transformed numerical matrices as CSV files.

The selected candidate is currently Random Forest, based on validation MAE.
`price_pipeline.joblib` does not contain predictions from every candidate.

## 7. How `train.py` uses preprocessing

The training script:

1. Reads the training and validation CSV files.
2. Checks that the saved preprocessing matches those files.
3. Loads the fitted preprocessing objects.
4. Transforms training inputs using their saved rules.
5. Fits Linear Regression and Random Forest on the transformed training inputs.
6. Creates complete pipelines containing preprocessing and each fitted model.
7. Compares validation predictions.
8. Saves the candidates and the selected pipeline.

A constant training-median predictor is also saved as a benchmark. It is not
a third candidate competing as one of the two requested regression models.

The saved preprocessing is not refitted during this training step.
The training stage does not evaluate the test set. The separate `evaluate.py`
stage has now evaluated the frozen selected model.

## 8. Correct flow for new inputs

**Load a complete candidate and give it raw car details.**

```text
Raw car details
    -> Candidate pipeline
        -> Saved preprocessing
        -> Trained model
    -> Estimated price
```

Do not separately preprocess the inputs and then pass the processed matrix to
the candidate's `.predict()`. The candidate already includes preprocessing and
expects the raw input columns.

Example, run from the project root using the project environment:

```python
import joblib
import pandas as pd

new_car = pd.DataFrame(
    [{
        "brand": "BMW",
        "model": "320",
        "body": "sedan",
        "year": 2008,
        "mileage": 150,
        "engine_volume": 2.0,
        "fuel": "Petrol",
        "registration": "yes",
    }]
)

pipeline = joblib.load(r"models\price_pipeline.joblib")
estimated_price = pipeline.predict(new_car)[0]
print(f"Estimated historical listing price: ${estimated_price:,.0f}")
```

There is no `selling_price` input: that is what the model predicts.

## 9. How to compare different models on the same car

Load each complete candidate separately:

```python
linear = joblib.load(r"models\candidates\linear_regression.joblib")
forest = joblib.load(r"models\candidates\random_forest.joblib")

linear_price = linear.predict(new_car)[0]
forest_price = forest.predict(new_car)[0]
```

Each pipeline applies its own saved preprocessing internally.

Random Forest contains many decision trees, but averages their predictions into
one price per input car. It does not return every tree's prediction by default.

## 10. When would I use a standalone preprocessing object?

Use it to inspect preprocessing or explicitly obtain numerical features:

```python
preprocessor = joblib.load(
    r"models\preprocessing\random_forest.joblib"
)
processed_inputs = preprocessor.transform(new_car)
print(processed_inputs.shape)
```

This returns processed inputs, not a price.

The app does not need to load this standalone object separately because
`models\price_pipeline.joblib` already includes a fitted preprocessing object.

## 11. Opening `.joblib` files

A `.joblib` file is not a readable text document. Load it with Python:

```powershell
.\.venv\Scripts\python.exe -c "import joblib; model = joblib.load(r'models\price_pipeline.joblib'); print(model)"
```

For human-readable training results, open:

```text
reports\training\model_comparison.csv
reports\training\training_report.json
reports\evaluation\evaluation_report.json
```

Only load trusted `.joblib` files. Loading one can execute code. Keep the project
code available and use compatible library versions when loading saved artifacts.

## 12. Changes do not automatically update saved models

- Editing `preprocessing.py` does not automatically rewrite preprocessing artifacts.
- Editing `train.py` does not automatically rewrite trained model artifacts.
- Adding new data does not automatically teach the saved model anything.

After changing the training data, recreate the splits and preprocessing, then
retrain models as appropriate. Keep the model and its preprocessing consistent.

## 13. Dataset and evaluation limitations

The dataset provides manufacturing years, not verified listing dates.
No listing year or car-age value has been invented.

The project predicts historical listing prices. It is not a verified current
Hyderabad valuation tool. Tutorial dollar prices are not INR, and the native
mileage-unit conversion is unverified. Validation results and final test results
are separate and neither establishes present-day market accuracy.

## Key takeaway

**The scripts teach. The fitted objects remember. The `.joblib` files preserve
those objects. A complete candidate pipeline prepares new inputs and predicts
their prices in one call.**
