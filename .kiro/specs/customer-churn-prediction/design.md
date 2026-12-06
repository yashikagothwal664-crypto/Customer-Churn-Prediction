# Design Document

## Overview

This document describes the technical design for the Customer Churn Prediction project. The system is a linear ML pipeline: raw telecom data moves through cleaning, feature engineering, preprocessing, model training, and evaluation, then the best model is served through a Streamlit web app. All work lives in a single Python repository with clearly separated concerns across `notebooks/`, `src/`, `models/`, `app/`, and `tests/`.

The design prioritises **clarity over cleverness** because the target audience is a beginner. Each stage is implemented both as a standalone `.py` script (reusable, testable) and as a Jupyter notebook (exploratory, narrated).

---

## Key Decisions

| Decision | Choice | Reason |
|---|---|---|
| Dataset | Telco Customer Churn (IBM/Kaggle) | Widely documented, beginner-friendly, ~7 000 rows |
| ML library | scikit-learn | Consistent API, great docs, Pipelines simplify inference |
| Serialisation | `joblib` | Recommended by scikit-learn for large numpy arrays |
| Encoding | Label Encoding for binary columns, One-Hot for multi-class | Keeps feature count manageable |
| Scaling | `StandardScaler` | Required by Logistic Regression; harmless for tree models |
| Split ratio | 80 / 20, `random_state=42` | Standard, reproducible |
| Test framework | `pytest` | Industry standard, beginner-friendly |
| Dashboard | Streamlit | Minimal boilerplate, runs locally with one command |

---

## Architecture

The project follows a **linear data pipeline** pattern. Each box is a distinct script or notebook section.

```mermaid
flowchart TD
    A[Raw CSV\ndata/raw/] --> B[01 Data Collection\nnotebooks/01_data_collection.ipynb]
    B --> C[02 Data Understanding\nnotebooks/02_data_understanding.ipynb]
    C --> D[03 EDA\nnotebooks/03_eda.ipynb]
    D --> E[src/data_cleaning.py]
    E --> F[data/processed/cleaned_data.csv]
    F --> G[src/feature_engineering.py]
    G --> H[data/processed/featured_data.csv]
    H --> I[src/preprocessing.py]
    I --> J[data/processed/X_train.csv\nX_test / y_train / y_test]
    J --> K[src/model_training.py\n04_model_training.ipynb]
    K --> L[models/*.joblib]
    L --> M[05_model_evaluation.ipynb]
    M --> N[reports/figures/]
    L --> O[src/predict.py]
    L --> P[app/app.py\nStreamlit Dashboard]
    J --> Q[tests/test_pipeline.py]
```

---

## Components and Interfaces

### 1 — `src/data_cleaning.py`

**Purpose:** Load raw CSV, fix dtypes, handle missing values, drop irrelevant columns, save cleaned data.

```
load_raw_data(filepath: str) -> pd.DataFrame
    Loads CSV from filepath. Raises FileNotFoundError with a friendly message if missing.

clean_data(df: pd.DataFrame) -> pd.DataFrame
    1. Convert TotalCharges to float (pd.to_numeric, errors='coerce').
    2. Drop rows where TotalCharges is NaN (typically ~11 rows with 0 tenure).
    3. Drop the customerID column.
    4. Return cleaned DataFrame.

save_cleaned_data(df: pd.DataFrame, output_path: str) -> None
    Saves df to output_path as CSV without the index.
```

### 2 — `src/feature_engineering.py`

**Purpose:** Add derived columns that may improve model signal.

```
add_tenure_group(df: pd.DataFrame) -> pd.DataFrame
    Bins 'tenure' into 6 labelled groups using pd.cut:
      0-12  → "0-12 months"
      13-24 → "13-24 months"
      25-36 → "25-36 months"
      37-48 → "37-48 months"
      49-60 → "49-60 months"
      61-72 → "61-72 months"

add_services_count(df: pd.DataFrame) -> pd.DataFrame
    Sums binary (Yes/No → 1/0) add-on service columns:
    ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
     'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    Stores result in 'services_count' (integer 0-8).

engineer_features(df: pd.DataFrame) -> pd.DataFrame
    Calls add_tenure_group then add_services_count. Returns enriched DataFrame.

save_featured_data(df: pd.DataFrame, output_path: str) -> None
    Saves enriched DataFrame to output_path.
```

### 3 — `src/preprocessing.py`

**Purpose:** Encode categoricals, scale numerics, split into train/test.

```
encode_features(df: pd.DataFrame) -> pd.DataFrame
    - Binary Yes/No columns → LabelEncoder (1/0).
    - Multi-class columns (InternetService, Contract, PaymentMethod,
      tenure_group) → pd.get_dummies (drop_first=True to avoid multicollinearity).
    - Encode target: Churn Yes→1, No→0.

scale_numeric_features(X: pd.DataFrame, fit: bool = True,
                        scaler=None) -> (pd.DataFrame, StandardScaler)
    If fit=True, fits a new StandardScaler on X and transforms.
    If fit=False, uses the provided scaler to transform (for test set / inference).
    Returns transformed DataFrame and the fitted scaler.

split_data(df: pd.DataFrame, target: str = 'Churn',
           test_size: float = 0.2, random_state: int = 42)
    -> (X_train, X_test, y_train, y_test)
    Splits and returns four DataFrames/Series.

save_splits(X_train, X_test, y_train, y_test, output_dir: str) -> None
    Saves each split as a separate CSV in output_dir.
```

### 4 — `src/model_training.py`

**Purpose:** Train three classifiers, print cross-validation scores, save models.

```
build_pipeline(model) -> Pipeline
    Returns a Pipeline([('model', model)]).
    Note: Preprocessing is applied upstream in preprocessing.py;
    the Pipeline here wraps the estimator for clean serialisation.

train_and_evaluate(pipeline, X_train, y_train, cv: int = 5) -> dict
    Fits pipeline on training data.
    Returns {'model_name': str, 'cv_mean': float, 'cv_std': float}.

save_model(pipeline, model_name: str, output_dir: str) -> None
    Saves pipeline to output_dir/<model_name>.joblib using joblib.dump.

Models trained:
  - LogisticRegression(max_iter=1000, random_state=42)
  - RandomForestClassifier(n_estimators=100, random_state=42)
  - GradientBoostingClassifier(n_estimators=100, random_state=42)
```

### 5 — `src/predict.py`

**Purpose:** Load a saved model and produce a prediction for one customer record.

```
load_model(model_path: str) -> Pipeline
    Loads and returns a joblib model. Raises FileNotFoundError with a helpful message.

predict_churn(model, customer_dict: dict) -> dict
    Converts customer_dict to a one-row DataFrame.
    Validates that all expected feature columns are present; raises ValueError listing any missing keys.
    Returns {'prediction': 'Churn' | 'No Churn', 'probability': float (0.0-1.0)}.
```

### 6 — `app/app.py`

**Purpose:** Streamlit dashboard — input form + prediction display.

Key layout sections:
- **Header:** title, short description, usage instructions.
- **Input sidebar / form:** one widget per feature (sliders for `tenure`, `MonthlyCharges`, `TotalCharges`; selectboxes for all categorical features).
- **Predict button:** calls `predict_churn` from `src/predict.py`.
- **Result panel:** shows "🔴 This customer is likely to churn" or "🟢 This customer is NOT likely to churn", plus probability as a percentage and a plain-English explanation.
- **Error state:** if model file missing, shows `st.error("Model not found. Please run model training first.")`.

### 7 — `tests/test_pipeline.py`

Three test functions using `pytest` and synthetic DataFrame fixtures:

```
test_clean_data_converts_total_charges()
    Given a DataFrame with TotalCharges as mixed string/float,
    assert output dtype is float64 and NaN rows are dropped.

test_feature_engineering_adds_columns()
    Given a cleaned DataFrame,
    assert 'tenure_group' and 'services_count' columns exist in output.

test_predict_returns_valid_output(tmp_model)
    Given a trained toy model saved to a temp path,
    assert prediction is in {'Churn', 'No Churn'} and 0.0 <= probability <= 1.0.
```

---

## Data Models

### Raw Dataset Columns (key subset)

| Column | Type | Notes |
|---|---|---|
| customerID | object | Dropped — no predictive value |
| gender | object | Male / Female |
| SeniorCitizen | int64 | 0 or 1 |
| Partner | object | Yes / No |
| Dependents | object | Yes / No |
| tenure | int64 | Months with the company (0–72) |
| PhoneService | object | Yes / No |
| MultipleLines | object | Yes / No / No phone service |
| InternetService | object | DSL / Fiber optic / No |
| OnlineSecurity | object | Yes / No / No internet service |
| OnlineBackup | object | Yes / No / No internet service |
| DeviceProtection | object | Yes / No / No internet service |
| TechSupport | object | Yes / No / No internet service |
| StreamingTV | object | Yes / No / No internet service |
| StreamingMovies | object | Yes / No / No internet service |
| Contract | object | Month-to-month / One year / Two year |
| PaperlessBilling | object | Yes / No |
| PaymentMethod | object | 4 options |
| MonthlyCharges | float64 | Monthly bill amount |
| TotalCharges | object → float64 | Lifetime charges (needs type fix) |
| Churn | object → int | Target: Yes→1, No→0 |

### Engineered Columns

| Column | Type | Description |
|---|---|---|
| tenure_group | category | Labelled bin of tenure (6 groups) |
| services_count | int | Count of active add-on services (0–8) |

---

## Error Handling

| Scenario | Handling |
|---|---|
| Raw CSV not found | `load_raw_data` raises `FileNotFoundError` with path hint; notebook catches and prints message |
| TotalCharges non-numeric | `pd.to_numeric(errors='coerce')` → NaN → rows dropped with count reported |
| Missing feature in prediction input | `predict_churn` raises `ValueError` listing missing keys |
| Model file not found at app start | Streamlit app shows `st.error()` message; does not crash |
| Test failures | `pytest` reports which assertion failed with the actual vs expected value |

---

## Folder Structure (final state)

```
Customer-Churn-Prediction/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
│       ├── cleaned_data.csv
│       ├── featured_data.csv
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_understanding.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── model_training.py
│   └── predict.py
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   └── gradient_boosting.joblib
├── app/
│   └── app.py
├── tests/
│   └── test_pipeline.py
├── reports/
│   ├── figures/
│   │   ├── correlation_heatmap.png
│   │   ├── roc_curve_comparison.png
│   │   └── confusion_matrix_<model>.png (×3)
│   └── project_report.md
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Testing Strategy

This is a beginner project, so the testing strategy favours **unit tests over integration tests**, keeping friction low.

| Test type | Tool | What is tested |
|---|---|---|
| Unit — data cleaning | `pytest` | dtype conversion, NaN handling, column dropping |
| Unit — feature engineering | `pytest` | New column presence and value ranges |
| Unit — prediction | `pytest` | Output schema (class label + probability bounds) |
| Manual — notebooks | Jupyter "Run All" | End-to-end visual check; no assertion framework |
| Manual — Streamlit app | Browser | Input → prediction flow; visual check |

Property-based testing is not used here. The data transformations are deterministic mappings (dtype casts, binning, encoding) that are better verified with concrete example-based assertions. Notebook outputs and Streamlit rendering are side-effect-only and not suitable for property testing.

---

## Notebook Narration Plan

Each notebook opens with a markdown cell following this pattern:

```
## Notebook N: <Title>
**What you will learn:** <one sentence>
**What this notebook produces:** <output file or figure>
**Estimated run time:** < 1 minute
```

This gives a beginner immediate orientation before they run a single cell.

---

## Correctness Properties

The core transformations in this project are deterministic mappings (type casts, bin assignments, label encoding). Property-based testing is not the right fit here — a generated random string passed to `pd.to_numeric` will always coerce to NaN, and a randomly generated tenure integer will always map to exactly one bin. These behaviors are better verified with the concrete example-based `pytest` tests described in the Testing Strategy section.

Where applicable, the following invariants guide those tests:

### Property 1: Cleaning produces valid numeric TotalCharges

For every row in the output of `clean_data`, `TotalCharges` is a finite float and the `customerID` column is absent.

**Validates: Requirements 4.1, 4.2, 4.3**

Implemented as an example-based unit test in `tests/test_pipeline.py` using a synthetic DataFrame with known mixed-type TotalCharges values.

### Property 2: Feature engineering stays within defined bounds

For every row in the output of `engineer_features`, `tenure_group` is one of the six defined label strings, and `services_count` satisfies `0 <= services_count <= 8`.

**Validates: Requirements 5.1, 5.2**

Implemented as an example-based unit test in `tests/test_pipeline.py` using a synthetic DataFrame covering boundary tenure values (0 and 72).

### Property 3: Prediction output is always a valid schema

For any valid customer feature dictionary passed to `predict_churn`, the returned dict contains `prediction` in `{'Churn', 'No Churn'}` and `probability` in `[0.0, 1.0]`.

**Validates: Requirements 9.2, 9.3**

Implemented as an example-based unit test in `tests/test_pipeline.py` using a toy trained model and a fixed sample input.

These properties are implemented as example-based unit tests rather than property tests because the transformations are deterministic mappings over a fixed schema; random generation adds no additional coverage here.
