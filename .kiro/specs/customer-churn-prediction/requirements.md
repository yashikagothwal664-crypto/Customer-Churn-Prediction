# Requirements Document

## Introduction

This project builds an end-to-end Customer Churn Prediction system for a telecom dataset. The system takes raw customer data, cleans and explores it, engineers meaningful features, trains and compares multiple machine-learning classifiers, evaluates them rigorously, and deploys the best model as an interactive Streamlit web application. The target audience is a beginner Python and ML learner, so every phase is broken into small, digestible steps with clear explanations.

**Goal:** Given a telecom customer's account and usage attributes, predict whether that customer will churn (leave the service) so the business can intervene early.

---

## Glossary

| Term | Definition |
|---|---|
| **System** | The complete Customer Churn Prediction project, including all scripts, notebooks, and the web app |
| **Dataset** | The Telco Customer Churn CSV file (IBM Watson sample or Kaggle equivalent) containing customer account and service attributes |
| **Raw Data** | The unmodified CSV file stored in `data/raw/` |
| **Processed Data** | Cleaned, encoded, and scaled data stored in `data/processed/` |
| **EDA** | Exploratory Data Analysis — visual and statistical examination of the dataset to understand patterns and distributions |
| **Feature** | A single input column used to train the model (e.g., tenure, MonthlyCharges) |
| **Target Variable** | The `Churn` column (Yes/No) that the model predicts |
| **Churn** | A customer who has cancelled their telecom subscription |
| **Model** | A trained scikit-learn classifier that maps input features to a churn probability |
| **Pipeline** | A scikit-learn Pipeline object that chains preprocessing and model steps |
| **Evaluation Metrics** | Accuracy, Precision, Recall, F1-score, ROC-AUC used to measure model performance |
| **Confusion Matrix** | A table showing true positives, false positives, true negatives, and false negatives |
| **Streamlit Dashboard** | An interactive web app built with Streamlit that lets a user enter customer data and receive a churn prediction |
| **Notebook** | A Jupyter `.ipynb` file used for exploratory and experimental work |
| **Script** | A standalone `.py` file in `src/` that performs a specific pipeline stage |
| **Artifact** | Any saved output file such as a trained model (`.joblib`), a figure (`.png`), or processed CSV |

---

## Requirements

### Requirement 1: Data Collection and Loading

**User Story:** As a beginner learner, I want to load a real telecom churn dataset into the project so that I have a concrete starting point for all analysis and modeling work.

#### Acceptance Criteria

1.1 THE System SHALL provide a Jupyter notebook (`notebooks/01_data_collection.ipynb`) that downloads or loads the Telco Customer Churn CSV from a local path or public URL and saves it to `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

1.2 WHEN the raw CSV file is loaded, THE System SHALL display the first five rows, the shape of the DataFrame (rows × columns), and the list of all column names.

1.3 IF the raw data file is not found at the expected path, THEN THE System SHALL print a clear error message telling the user where to place the file and halt execution gracefully without raising an unhandled Python exception.

1.4 THE System SHALL include a markdown cell in the notebook explaining what the Telco dataset represents and what each major column means in plain English.

---

### Requirement 2: Data Understanding

**User Story:** As a beginner learner, I want to understand the structure and basic statistics of the dataset so that I know what I am working with before making any changes.

#### Acceptance Criteria

2.1 THE System SHALL provide a Jupyter notebook (`notebooks/02_data_understanding.ipynb`) that calls `.info()`, `.describe()`, and `.dtypes` on the loaded DataFrame and displays the results inline.

2.2 THE System SHALL identify and display the count and percentage of missing values for every column in the dataset.

2.3 THE System SHALL display the distribution of the Target Variable (churn vs. non-churn) as both a count and a percentage so that class imbalance is visible.

2.4 THE System SHALL include markdown explanations in the notebook describing what each output means in plain, beginner-friendly language.

---

### Requirement 3: Exploratory Data Analysis (EDA)

**User Story:** As a beginner learner, I want to visualize the relationships between customer attributes and churn so that I can discover patterns before building a model.

#### Acceptance Criteria

3.1 THE System SHALL provide a Jupyter notebook (`notebooks/03_eda.ipynb`) that generates a count-plot or bar chart for every categorical Feature colored by the Target Variable (Churn).

3.2 THE System SHALL generate histograms or KDE plots for every numeric Feature split by the Target Variable so that distributional differences between churners and non-churners are visible.

3.3 THE System SHALL generate a correlation heatmap of all numeric Features and save the figure to `reports/figures/correlation_heatmap.png`.

3.4 WHEN a plot is generated, THE System SHALL save it as a `.png` file in `reports/figures/` with a descriptive filename.

3.5 THE System SHALL include a markdown cell after each visualization group summarizing the most important observations in plain English.

---

### Requirement 4: Data Cleaning

**User Story:** As a beginner learner, I want to clean the raw dataset by fixing data-type issues and handling missing values so that the data is ready for feature engineering.

#### Acceptance Criteria

4.1 THE System SHALL provide a script (`src/data_cleaning.py`) and a corresponding notebook section that converts the `TotalCharges` column from object dtype to float, coercing non-numeric values to NaN.

4.2 WHEN missing values are detected after type conversion, THE System SHALL fill or drop them using a documented strategy and print the number of rows affected.

4.3 THE System SHALL remove the `customerID` column because it carries no predictive information.

4.4 WHEN cleaning is complete, THE System SHALL save the cleaned DataFrame to `data/processed/cleaned_data.csv` and print the final shape of the file.

4.5 THE System SHALL include inline comments in `src/data_cleaning.py` explaining every transformation step in plain English so a beginner can follow along.

---

### Requirement 5: Feature Engineering

**User Story:** As a beginner learner, I want to create new informative features from existing columns so that the model has richer signals to learn from.

#### Acceptance Criteria

5.1 THE System SHALL provide a script (`src/feature_engineering.py`) that creates a `tenure_group` feature by binning the `tenure` column into labeled ranges (e.g., "0–12 months", "13–24 months", etc.).

5.2 THE System SHALL create a `services_count` feature that sums the number of add-on services a customer has subscribed to (e.g., PhoneService, InternetService, OnlineSecurity, etc.).

5.3 WHEN feature engineering is complete, THE System SHALL save the enriched DataFrame to `data/processed/featured_data.csv`.

5.4 THE System SHALL include a markdown explanation in the notebook describing why each engineered feature might help predict churn.

---

### Requirement 6: Data Preprocessing

**User Story:** As a beginner learner, I want to encode categorical variables and scale numeric features so that the data is in the correct format for scikit-learn models.

#### Acceptance Criteria

6.1 THE System SHALL provide a script (`src/preprocessing.py`) that applies Label Encoding or One-Hot Encoding to all categorical columns and documents which method is used and why.

6.2 THE System SHALL apply Standard Scaling to all numeric features using `StandardScaler` from scikit-learn.

6.3 THE System SHALL split the processed data into training and test sets using an 80/20 ratio with a fixed `random_state=42` for reproducibility.

6.4 WHEN preprocessing is complete, THE System SHALL save `X_train`, `X_test`, `y_train`, and `y_test` as CSV files in `data/processed/`.

6.5 THE System SHALL print the shape of each split to confirm the data was divided correctly.

---

### Requirement 7: Model Training

**User Story:** As a beginner learner, I want to train multiple classification models so that I can compare them and understand which algorithm works best for this problem.

#### Acceptance Criteria

7.1 THE System SHALL provide a script (`src/model_training.py`) and notebook (`notebooks/04_model_training.ipynb`) that trains at least three classifiers: Logistic Regression, Random Forest, and Gradient Boosting (e.g., GradientBoostingClassifier or XGBoost if available).

7.2 THE System SHALL wrap each model inside a scikit-learn Pipeline that includes the preprocessing steps, so that training and inference use a single consistent object.

7.3 WHEN a model is trained, THE System SHALL print the training accuracy and cross-validation score (5-fold) to the console so the user can see learning progress.

7.4 THE System SHALL save every trained Pipeline to `models/` as a `.joblib` file named after the algorithm (e.g., `models/logistic_regression.joblib`).

7.5 THE System SHALL include a markdown cell in the notebook explaining what each algorithm does in simple terms before training it.

---

### Requirement 8: Model Comparison and Evaluation

**User Story:** As a beginner learner, I want to compare the performance of all trained models side by side so that I can confidently choose the best one to deploy.

#### Acceptance Criteria

8.1 THE System SHALL provide a notebook (`notebooks/05_model_evaluation.ipynb`) that loads all saved models and evaluates each on the held-out test set.

8.2 THE System SHALL display Accuracy, Precision, Recall, F1-score, and ROC-AUC for every model in a single comparison table.

8.3 THE System SHALL generate and save a Confusion Matrix plot for each model to `reports/figures/`.

8.4 THE System SHALL generate and save a single ROC curve plot comparing all models on the same axes to `reports/figures/roc_curve_comparison.png`.

8.5 THE System SHALL identify and print the name of the best-performing model based on ROC-AUC score.

8.6 THE System SHALL include markdown cells explaining what each metric means and why ROC-AUC is a good choice for imbalanced churn datasets.

---

### Requirement 9: Churn Prediction on New Data

**User Story:** As a beginner learner, I want to use the best trained model to predict churn for a single new customer record so that I can see the full end-to-end flow working.

#### Acceptance Criteria

9.1 THE System SHALL provide a script (`src/predict.py`) that loads the best saved model from `models/` and accepts a dictionary of customer attributes as input.

9.2 WHEN given a valid customer dictionary, THE System SHALL return and print both the predicted class (Churn / No Churn) and the probability of churning (0.0–1.0).

9.3 IF a required feature is missing from the input dictionary, THEN THE System SHALL raise a descriptive `ValueError` naming the missing field.

9.4 THE System SHALL include a sample call in the script's `__main__` block so a beginner can run `python src/predict.py` and immediately see a prediction example.

---

### Requirement 10: Streamlit Dashboard

**User Story:** As a beginner learner, I want an interactive web app where I can enter customer details and instantly see a churn prediction so that I can demonstrate the project to others.

#### Acceptance Criteria

10.1 THE System SHALL provide a Streamlit application (`app/app.py`) with a sidebar or form containing input widgets for all key customer features (e.g., sliders for numeric features, dropdowns for categorical features).

10.2 WHEN the user clicks a "Predict" button, THE System SHALL load the best saved model, run inference, and display the prediction result ("Churn" or "No Churn") with the churn probability as a percentage.

10.3 THE System SHALL display a brief plain-English explanation below the prediction result describing what the result means for the customer.

10.4 THE System SHALL display the project title, a short description, and instructions for use at the top of the page so a first-time visitor understands the app immediately.

10.5 IF the saved model file is not found when the app starts, THEN THE System SHALL display a user-friendly error message on the page instructing the user to train the model first.

10.6 WHERE the user's browser supports it, THE System SHALL apply basic custom styling (page title, layout="wide") to make the app visually clear.

---

### Requirement 11: Testing

**User Story:** As a beginner learner, I want automated tests for the core functions so that I can verify my code is correct and learn good software practices.

#### Acceptance Criteria

11.1 THE System SHALL provide a `tests/` directory containing at least one test file (`tests/test_pipeline.py`) with unit tests written using `pytest`.

11.2 THE System SHALL include a test that verifies the data-cleaning function converts `TotalCharges` to float and drops or fills the resulting NaN values correctly.

11.3 THE System SHALL include a test that verifies the feature-engineering function creates the `tenure_group` and `services_count` columns in the output DataFrame.

11.4 THE System SHALL include a test that verifies the prediction function returns a valid class label and a probability value between 0.0 and 1.0.

11.5 WHEN all tests are run with `pytest tests/`, THE System SHALL produce a passing test suite with no errors under the project's installed dependencies.

---

### Requirement 12: Documentation

**User Story:** As a beginner learner, I want clear documentation throughout the project so that I can understand every decision and revisit the project later.

#### Acceptance Criteria

12.1 THE System SHALL update `README.md` with a complete project description, folder structure, setup instructions, and a step-by-step guide to running each phase.

12.2 THE System SHALL include a docstring on every Python function in `src/` describing its purpose, parameters, and return value in plain English.

12.3 THE System SHALL include a markdown cell at the top of every notebook explaining its purpose and what the learner will accomplish by running it.

12.4 THE System SHALL provide a `reports/project_report.md` summarizing the problem statement, EDA findings, model comparison results, and conclusions in a format a beginner can share with others.
