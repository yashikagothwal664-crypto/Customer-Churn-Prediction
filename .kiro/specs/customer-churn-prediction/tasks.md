# Implementation Plan: Customer Churn Prediction

## Overview

This plan breaks the project into 12 small phases, each producing a concrete deliverable you can verify before moving on. Phases follow the data flow: collect → understand → explore → clean → engineer → preprocess → train → evaluate → predict → dashboard → test → document. Every task is sized so a beginner can complete it in one focused session.

## Tasks

## Phase 1: Project Setup and Data Collection

- [ ] 1.1 Verify that all packages in `requirements.txt` install successfully by running `pip install -r requirements.txt` in a clean virtual environment and confirming no errors appear.
  _Requirements: 1.1_

- [ ] 1.2 Download the Telco Customer Churn CSV from Kaggle (search "Telco Customer Churn IBM") and save it to `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
  _Requirements: 1.1_

- [ ] 1.3 Create `notebooks/01_data_collection.ipynb` with cells that load the CSV using `pd.read_csv`, print `.head()`, `.shape`, and `.columns`, and display a markdown explanation of what each major column means.
  _Requirements: 1.1, 1.2, 1.4_

- [ ] 1.4 Add error-handling logic in the notebook so that if the file is missing, a friendly `FileNotFoundError` message is printed and the notebook stops gracefully.
  _Requirements: 1.3_

> **Checkpoint 1:** Run all cells in `01_data_collection.ipynb` — the DataFrame should load with 7 043 rows and 21 columns and no Python exceptions.

---

## Phase 2: Data Understanding

- [ ] 2.1 Create `notebooks/02_data_understanding.ipynb` with cells that call `.info()`, `.describe()`, and `.dtypes` on the loaded DataFrame and display the results inline.
  _Requirements: 2.1_

- [ ] 2.2 Add a cell that computes and displays the count and percentage of missing values per column.
  _Requirements: 2.2_

- [ ] 2.3 Add a cell that shows the distribution of the `Churn` column as both a raw count and a percentage, so the class imbalance is visible.
  _Requirements: 2.3_

- [ ] 2.4 Add a markdown cell after each output section that explains what the numbers mean in plain English (e.g., "About 26% of customers have churned — this means the dataset is imbalanced").
  _Requirements: 2.4_

> **Checkpoint 2:** Run all cells in `02_data_understanding.ipynb` — all outputs should display without errors and each has a markdown explanation beneath it.

---

## Phase 3: Exploratory Data Analysis

- [ ] 3.1 Create `notebooks/03_eda.ipynb`. Add cells that generate a count-plot or bar chart for each categorical column (gender, Contract, InternetService, etc.) colored by Churn.
  _Requirements: 3.1_

- [ ] 3.2 Add cells that generate histograms or KDE plots for each numeric column (tenure, MonthlyCharges, TotalCharges) split by Churn.
  _Requirements: 3.2_

- [ ] 3.3 Add a cell that generates a correlation heatmap of all numeric columns using Seaborn and saves the figure to `reports/figures/correlation_heatmap.png`.
  _Requirements: 3.3_

- [ ] 3.4 Save each plot to `reports/figures/` with a descriptive filename (e.g., `churn_by_contract.png`) using `fig.savefig(...)`.
  _Requirements: 3.4_

- [ ] 3.5 Add a markdown summary cell after each visualization group listing the two or three most interesting observations in plain English.
  _Requirements: 3.5_

> **Checkpoint 3:** Run all cells in `03_eda.ipynb` — all plots render inline and the `reports/figures/` folder contains at least five saved `.png` files.

---

## Phase 4: Data Cleaning

- [ ] 4.1 Create `src/data_cleaning.py` with three functions: `load_raw_data`, `clean_data`, and `save_cleaned_data` matching the signatures in the design document.
  _Requirements: 4.1, 4.2, 4.3, 4.4_

- [ ] 4.2 In `clean_data`, convert `TotalCharges` to float using `pd.to_numeric(errors='coerce')`, drop rows where it becomes NaN, and drop the `customerID` column. Print how many rows were dropped.
  _Requirements: 4.1, 4.2, 4.3_

- [ ] 4.3 Add inline comments to every logic step in `src/data_cleaning.py` explaining what it does and why.
  _Requirements: 4.5_

- [ ] 4.4 Call `save_cleaned_data` to write `data/processed/cleaned_data.csv` and print the final DataFrame shape.
  _Requirements: 4.4_

- [ ] 4.5 Add a notebook section in `03_eda.ipynb` (or a new short cell block) that calls `clean_data` and shows before/after shapes to confirm the cleaning worked.
  _Requirements: 4.4_

> **Checkpoint 4:** Run `python src/data_cleaning.py` — `cleaned_data.csv` appears in `data/processed/` with ~7 032 rows and 20 columns (customerID removed).

---

## Phase 5: Feature Engineering

- [ ] 5.1 Create `src/feature_engineering.py` with functions `add_tenure_group`, `add_services_count`, `engineer_features`, and `save_featured_data` matching the design signatures.
  _Requirements: 5.1, 5.2, 5.3_

- [ ] 5.2 Implement `add_tenure_group` using `pd.cut` with the six bins and labels defined in the design document.
  _Requirements: 5.1_

- [ ] 5.3 Implement `add_services_count` by mapping Yes→1 / No or "No *service"→0 for the eight add-on columns and summing them into `services_count`.
  _Requirements: 5.2_

- [ ] 5.4 Call `save_featured_data` to write `data/processed/featured_data.csv`.
  _Requirements: 5.3_

- [ ] 5.5 Add a markdown explanation in the notebook describing why `tenure_group` and `services_count` might help the model (e.g., "long-tenured customers churn less; customers with more services have more to lose").
  _Requirements: 5.4_

> **Checkpoint 5:** Run `python src/feature_engineering.py` — `featured_data.csv` exists and contains both `tenure_group` and `services_count` columns with no NaN values.

---

## Phase 6: Preprocessing

- [ ] 6.1 Create `src/preprocessing.py` with functions `encode_features`, `scale_numeric_features`, `split_data`, and `save_splits` matching the design signatures.
  _Requirements: 6.1, 6.2, 6.3, 6.4_

- [ ] 6.2 In `encode_features`, apply `LabelEncoder` to binary Yes/No columns and `pd.get_dummies(drop_first=True)` to multi-class columns. Document which approach is used for each column in an inline comment.
  _Requirements: 6.1_

- [ ] 6.3 Apply `StandardScaler` to `tenure`, `MonthlyCharges`, `TotalCharges`, and `services_count`. Save the fitted scaler to `models/scaler.joblib` so it can be reused at inference time.
  _Requirements: 6.2_

- [ ] 6.4 Split the data 80/20 with `random_state=42` and save all four splits to `data/processed/`.
  _Requirements: 6.3, 6.4_

- [ ] 6.5 Print the shape of each split (e.g., "X_train: (5625, 26)") to confirm the split.
  _Requirements: 6.5_

> **Checkpoint 6:** Run `python src/preprocessing.py` — four CSV files appear in `data/processed/` and all shapes print correctly.

---

## Phase 7: Model Training

- [ ] 7.1 Create `src/model_training.py` with functions `build_pipeline`, `train_and_evaluate`, and `save_model` matching the design signatures.
  _Requirements: 7.1, 7.2, 7.3, 7.4_

- [ ] 7.2 Instantiate and train three models: `LogisticRegression(max_iter=1000, random_state=42)`, `RandomForestClassifier(n_estimators=100, random_state=42)`, and `GradientBoostingClassifier(n_estimators=100, random_state=42)`.
  _Requirements: 7.1_

- [ ] 7.3 For each model, run 5-fold cross-validation on the training set using `cross_val_score` and print the mean and standard deviation.
  _Requirements: 7.3_

- [ ] 7.4 Save each trained pipeline to `models/` as `logistic_regression.joblib`, `random_forest.joblib`, and `gradient_boosting.joblib`.
  _Requirements: 7.4_

- [ ] 7.5 Create `notebooks/04_model_training.ipynb`. Add a markdown cell before each model that explains what the algorithm does in two or three plain-English sentences (no jargon).
  _Requirements: 7.5_

> **Checkpoint 7:** Run `python src/model_training.py` — three `.joblib` files appear in `models/` and cross-validation scores print for all three models.

---

## Phase 8: Model Evaluation

- [ ] 8.1 Create `notebooks/05_model_evaluation.ipynb`. Load all three saved models using `joblib.load` and the held-out test set from `data/processed/`.
  _Requirements: 8.1_

- [ ] 8.2 Compute Accuracy, Precision, Recall, F1-score, and ROC-AUC for each model on the test set and display them in a single Pandas DataFrame comparison table.
  _Requirements: 8.2_

- [ ] 8.3 Generate a Confusion Matrix plot for each model using Seaborn's `heatmap` and save each to `reports/figures/confusion_matrix_<model_name>.png`.
  _Requirements: 8.3_

- [ ] 8.4 Generate a ROC curve plot for all three models on the same axes using `RocCurveDisplay` and save it to `reports/figures/roc_curve_comparison.png`.
  _Requirements: 8.4_

- [ ] 8.5 Print a final statement identifying the best model by name (the one with the highest ROC-AUC).
  _Requirements: 8.5_

- [ ] 8.6 Add markdown cells explaining what Precision, Recall, F1, and ROC-AUC mean in plain English, and why ROC-AUC is preferred for imbalanced datasets like this one.
  _Requirements: 8.6_

> **Checkpoint 8:** Run all cells in `05_model_evaluation.ipynb` — the comparison table displays, six figures are saved to `reports/figures/`, and the best model is identified.

---

## Phase 9: Prediction Script

- [ ] 9.1 Create `src/predict.py` with functions `load_model` and `predict_churn` matching the design signatures.
  _Requirements: 9.1, 9.2_

- [ ] 9.2 In `predict_churn`, validate that all expected feature columns are present in the input dictionary and raise a descriptive `ValueError` listing any missing keys.
  _Requirements: 9.3_

- [ ] 9.3 Add a `if __name__ == "__main__":` block containing a sample customer dictionary and a call to `predict_churn`, so running `python src/predict.py` prints a demonstration prediction.
  _Requirements: 9.4_

> **Checkpoint 9:** Run `python src/predict.py` — the script prints a churn class ("Churn" or "No Churn") and a probability between 0.0 and 1.0 without any errors.

---

## Phase 10: Streamlit Dashboard

- [ ] 10.1 Create `app/app.py`. Set the page config with `st.set_page_config(page_title="Customer Churn Predictor", layout="wide")`. Add a title, short description, and usage instructions at the top.
  _Requirements: 10.4, 10.6_

- [ ] 10.2 Add a sidebar or form containing input widgets for all key features: sliders for `tenure`, `MonthlyCharges`, `TotalCharges`; selectboxes for all categorical features.
  _Requirements: 10.1_

- [ ] 10.3 Add a "Predict" button that calls `predict_churn` from `src/predict.py` and displays the result ("🔴 Churn" or "🟢 No Churn") with the probability as a percentage.
  _Requirements: 10.2_

- [ ] 10.4 Add a plain-English explanation below the result (e.g., "This customer has a 78% chance of leaving. Consider offering a loyalty discount.").
  _Requirements: 10.3_

- [ ] 10.5 Add a check at app startup that tests whether the best model file exists. If not, display `st.error("Model not found. Please run src/model_training.py first.")` and stop.
  _Requirements: 10.5_

> **Checkpoint 10:** Run `streamlit run app/app.py` — the app opens in the browser, all widgets appear, and clicking Predict shows a result without errors.

---

## Phase 11: Tests

- [ ] 11.1 Create the `tests/` directory and an empty `tests/__init__.py` file.
  _Requirements: 11.1_

- [ ] 11.2 Create `tests/test_pipeline.py`. Write `test_clean_data_converts_total_charges` using a small synthetic DataFrame with mixed TotalCharges types. Assert output dtype is float64 and rows with non-numeric TotalCharges are dropped.
  _Requirements: 11.2_

- [ ] 11.3 Write `test_feature_engineering_adds_columns` using a synthetic DataFrame. Assert that after calling `engineer_features`, both `tenure_group` and `services_count` columns exist and all values are within their defined ranges.
  _Requirements: 11.3_

- [ ] 11.4 Write `test_predict_returns_valid_output` using a small toy LogisticRegression model trained on synthetic data saved to a temp path. Assert prediction is in `{'Churn', 'No Churn'}` and `0.0 <= probability <= 1.0`.
  _Requirements: 11.4_

- [ ] 11.5 Run `pytest tests/` and confirm all three tests pass with green output.
  _Requirements: 11.5_

> **Checkpoint 11:** `pytest tests/` exits with code 0 and shows 3 passed.

---

## Phase 12: Documentation

- [ ] 12.1 Update `README.md` to include: project description, folder structure table, setup instructions (venv creation, pip install), step-by-step guide to running each phase in order, and how to launch the Streamlit app.
  _Requirements: 12.1_

- [ ] 12.2 Add a Google-style docstring to every function in `src/data_cleaning.py`, `src/feature_engineering.py`, `src/preprocessing.py`, `src/model_training.py`, and `src/predict.py`.
  _Requirements: 12.2_

- [ ] 12.3 Verify that every notebook has a markdown cell at the top following the template: "What you will learn / What this notebook produces / Estimated run time".
  _Requirements: 12.3_

- [ ] 12.4 Create `reports/project_report.md` containing: problem statement, key EDA findings (3–5 bullet points from the notebooks), model comparison table (copy from notebook output), and a conclusion paragraph with recommendations.
  _Requirements: 12.4_

> **Checkpoint 12:** All five `src/` files have docstrings, all five notebooks open with the standard header cell, and `reports/project_report.md` exists and is readable.

---

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2"] },
    { "id": 1, "tasks": ["1.3", "1.4"] },
    { "id": 2, "tasks": ["2.1", "2.2", "2.3", "2.4"] },
    { "id": 3, "tasks": ["3.1", "3.2", "3.3", "3.4", "3.5"] },
    { "id": 4, "tasks": ["4.1", "4.2", "4.3", "4.4", "4.5"] },
    { "id": 5, "tasks": ["5.1", "5.2", "5.3", "5.4", "5.5"] },
    { "id": 6, "tasks": ["6.1", "6.2", "6.3", "6.4", "6.5"] },
    { "id": 7, "tasks": ["7.1", "7.2", "7.3", "7.4", "7.5"] },
    { "id": 8, "tasks": ["8.1", "8.2", "8.3", "8.4", "8.5", "8.6"] },
    { "id": 9, "tasks": ["9.1", "9.2", "9.3"] },
    { "id": 10, "tasks": ["10.1", "10.2", "10.3", "10.4", "10.5"] },
    { "id": 11, "tasks": ["11.1", "11.2", "11.3", "11.4", "11.5"] },
    { "id": 12, "tasks": ["12.1", "12.2", "12.3", "12.4"] }
  ]
}
```

## Notes

- Complete each phase in order — later phases depend on the output files produced by earlier ones.
- Run the checkpoint command at the end of each phase before moving to the next.
- If a checkpoint fails, re-read the relevant task and check the inline comments in the corresponding `src/` file for hints.
- You do not need to understand every line of code immediately — reading the markdown cells in each notebook will tell you what each step accomplishes.
