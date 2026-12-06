"""
train.py
========
Loads the raw Telco Customer Churn dataset, runs the same cleaning steps
as preprocessing.py, then builds four complete scikit-learn Pipelines —
one per model — where each Pipeline contains BOTH the preprocessor and
the classifier in a single object.

Why bundle preprocessing inside the model Pipeline?
----------------------------------------------------
  • One .joblib file = everything needed to make a prediction on raw data.
  • No risk of accidentally using the wrong (or un-fitted) preprocessor.
  • The Streamlit app can call pipeline.predict(raw_df) directly.
  • Exactly zero test-data information leaks into training.

Models trained
--------------
  1. Logistic Regression  — fast, interpretable, good baseline
  2. Decision Tree        — easy to visualise, shows clear rules
  3. Random Forest        — ensemble of trees, usually more accurate
  4. Support Vector Machine (SVM) — powerful for binary classification

Run from the project root:
    py src/train.py
"""

import os
import warnings
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing  import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute          import SimpleImputer
from sklearn.compose         import ColumnTransformer
from sklearn.pipeline        import Pipeline
from sklearn.base            import clone
from sklearn.linear_model   import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix,
)

warnings.filterwarnings("ignore")

RAW_PATH  = os.path.join("data", "raw", "Telco-Customer-Churn.txt")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    df = pd.read_csv(filepath)
    print(f"Loaded raw data: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def prepare_data(df):
    df = df.copy()
    before = len(df)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    print(f"Dropped {before - len(df)} blank TotalCharges rows")
    df = df.drop(columns=["customerID"])
    le = LabelEncoder()
    df["Churn"] = le.fit_transform(df["Churn"])
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    return X, y


def split_data(X, y, test_size=0.20, random_state=42):
    return train_test_split(X, y, test_size=test_size,
                            random_state=random_state, stratify=y)


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "str"]).columns.tolist()
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ])


def build_model_pipelines(preprocessor):
    return {
        "Logistic Regression": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42,
                                               class_weight="balanced")),
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", DecisionTreeClassifier(max_depth=5, random_state=42,
                                                   class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42,
                                                   class_weight="balanced", n_jobs=-1)),
        ]),
        "SVM": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", SVC(kernel="rbf", probability=True, random_state=42,
                               class_weight="balanced")),
        ]),
    }


def train_and_evaluate(pipelines, X_train, X_test, y_train, y_test):
    results = []
    for name, pipeline in pipelines.items():
        print(f"Training: {name}")
        pipeline.fit(X_train, y_train)
        y_pred  = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        results.append({
            "Model":     name,
            "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1-score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC-AUC":   round(roc_auc_score(y_test, y_proba), 4),
        })
        print(classification_report(y_test, y_pred,
              target_names=["No Churn", "Churn"], zero_division=0))
    return pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)


def save_pipelines(pipelines, model_dir=MODEL_DIR):
    name_to_file = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree":       "decision_tree.joblib",
        "Random Forest":       "random_forest.joblib",
        "SVM":                 "svm.joblib",
    }
    for name, pipeline in pipelines.items():
        path = os.path.join(model_dir, name_to_file[name])
        joblib.dump(pipeline, path)
        print(f"Saved {name_to_file[name]} ({os.path.getsize(path)//1024} KB)")


def main():
    df = load_data(RAW_PATH)
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    preprocessor = build_preprocessor(X_train)
    pipelines = build_model_pipelines(preprocessor)
    results_df = train_and_evaluate(pipelines, X_train, X_test, y_train, y_test)
    print(results_df.to_string(index=False))
    save_pipelines(pipelines)
    best_name = results_df.iloc[0]["Model"]
    with open(os.path.join(MODEL_DIR, "best_model.txt"), "w") as f:
        f.write(best_name)
    print(f"Best model: {best_name}")


if __name__ == "__main__":
    main()
