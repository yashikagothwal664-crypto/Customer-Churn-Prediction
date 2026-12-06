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

# ---------------------------------------------------------------------------
# 0.  Imports
# ---------------------------------------------------------------------------
import os
import warnings
import pandas as pd
import numpy as np
import joblib

# scikit-learn — data splitting
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score

# scikit-learn — preprocessing
from sklearn.preprocessing  import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute          import SimpleImputer
from sklearn.compose         import ColumnTransformer
from sklearn.pipeline        import Pipeline

# scikit-learn — classifiers
from sklearn.linear_model   import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC

# scikit-learn — evaluation
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

# Suppress convergence warnings so output stays readable for a beginner
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# 1.  Paths
# ---------------------------------------------------------------------------
RAW_PATH  = os.path.join("data", "raw", "Telco-Customer-Churn.txt")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 2.  Load raw data
# ---------------------------------------------------------------------------
def load_data(filepath: str) -> pd.DataFrame:
    """
    Read the raw CSV into a DataFrame.

    The file has a .txt extension but is formatted as a standard
    comma-separated file, so pd.read_csv handles it without any extra
    settings.

    Parameters
    ----------
    filepath : str  — path to the .txt / .csv file

    Returns
    -------
    pd.DataFrame    — raw, unmodified data
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n❌  Data file not found: {filepath}\n"
            "    → Place Telco-Customer-Churn.txt in data/raw/"
        )
    df = pd.read_csv(filepath)
    print(f"✅  Loaded raw data  →  {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 3.  Clean + prepare data
# ---------------------------------------------------------------------------
def prepare_data(df: pd.DataFrame):
    """
    Apply all cleaning steps and return X (features) and y (target).

    Steps
    -----
    1. TotalCharges is stored as text because ~11 rows hold a blank
       space instead of a number.  pd.to_numeric(..., errors='coerce')
       converts the column to float and turns blank spaces into NaN.
    2. Drop the ~11 NaN rows — they are customers with 0 tenure who
       have never been billed.  Dropping 11 rows out of 7 043 is safe.
    3. Remove customerID — a random ID string with no predictive value.
    4. Encode the target column: Churn  Yes → 1,  No → 0.
    5. Separate X (all input columns) from y (Churn).

    Nothing here touches the raw file on disk.

    Parameters
    ----------
    df : pd.DataFrame  — raw DataFrame from load_data()

    Returns
    -------
    X : pd.DataFrame  — features (19 columns, text columns still as text)
    y : pd.Series     — binary target  (0 = stayed, 1 = churned)
    """
    df = df.copy()  # never mutate the original

    # Step 1 — fix TotalCharges dtype
    before = len(df)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Step 2 — drop rows where TotalCharges is now NaN
    df.dropna(subset=["TotalCharges"], inplace=True)
    print(f"🧹  Dropped {before - len(df)} blank TotalCharges row(s).  "
          f"Rows remaining: {len(df):,}")

    # Step 3 — remove customerID (no predictive value)
    df.drop(columns=["customerID"], inplace=True)

    # Step 4 — encode target  (LabelEncoder sorts alphabetically: No→0, Yes→1)
    le = LabelEncoder()
    df["Churn"] = le.fit_transform(df["Churn"])
    print(f"🎯  Target encoded  →  No=0, Yes=1  "
          f"| Churn rate: {df['Churn'].mean() * 100:.1f}%")

    # Step 5 — separate features from target
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    print(f"📐  Features shape: {X.shape}  |  Target shape: {y.shape}")
    return X, y


# ---------------------------------------------------------------------------
# 4.  Train / test split  (stratified to preserve churn ratio)
# ---------------------------------------------------------------------------
def split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.20,
          random_state: int = 42):
    """
    Split X and y into training and test sets.

    Why stratify?
    -------------
    Our dataset is imbalanced (~26 % churn).  stratify=y guarantees
    that both the training set and test set have the same ~26 % churn
    rate.  Without this, one split could end up with far fewer churners
    than the other, making evaluation unreliable.

    Why test_size=0.20?
    -------------------
    80 % of the data goes to training (more data = better learning).
    20 % is held back as the test set — a fair, unseen sample used only
    for final evaluation.  The model NEVER sees test rows during training.

    Why random_state=42?
    --------------------
    A fixed seed means you get the same split every time you run the
    script, so results are comparable across runs.

    Parameters
    ----------
    X            : pd.DataFrame
    y            : pd.Series
    test_size    : float  (default 0.20)
    random_state : int    (default 42)

    Returns
    -------
    X_train, X_test : pd.DataFrame
    y_train, y_test : pd.Series
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,       # ← preserve churn ratio in both halves
    )
    print(f"\n✂️   80/20 stratified split  (random_state={random_state})")
    print(f"    Train : {X_train.shape[0]:,} rows  "
          f"| churn rate: {y_train.mean() * 100:.1f}%")
    print(f"    Test  : {X_test.shape[0]:,} rows  "
          f"| churn rate: {y_test.mean() * 100:.1f}%")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 5.  Build preprocessor  (ColumnTransformer)
# ---------------------------------------------------------------------------
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Create a ColumnTransformer that applies different transformations to
    numerical and categorical columns.

    This object is NOT fitted here.  It will be fitted inside each model
    Pipeline on training data only — that is what prevents data leakage.

    Numerical columns  (SeniorCitizen, tenure, MonthlyCharges, TotalCharges)
    -------------------------------------------------------------------------
    Step 1 — SimpleImputer(strategy='median')
        Replace any NaN with the column's median value.
        (Defensive guard — there should be none after prepare_data.)
    Step 2 — StandardScaler
        Rescale to mean=0, std=1.
        Formula:  scaled_value = (value - mean) / std
        Why?  Logistic Regression and SVM are sensitive to feature scale.
        tenure ranges 0-72, MonthlyCharges ranges 18-119 — without scaling
        the model might think tenure is "more important" just because its
        numbers are larger.

    Categorical columns  (all remaining text columns)
    --------------------------------------------------
    Step 1 — SimpleImputer(strategy='most_frequent')
        Replace any NaN with the most common category in that column.
    Step 2 — OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        Convert each text category into a column of 0s and 1s.
        Example:  Contract 'Month-to-month' → [1, 0, 0]
                  Contract 'One year'       → [0, 1, 0]
                  Contract 'Two year'       → [0, 0, 1]
        handle_unknown='ignore' → if the app sends a category value not
        seen during training, produce all zeros instead of crashing.
        sparse_output=False     → return a plain NumPy array.

    Parameters
    ----------
    X : pd.DataFrame  — training features (used only for dtype detection)

    Returns
    -------
    ColumnTransformer  — unfitted; ready to be placed inside a Pipeline
    """
    # Detect column groups automatically from dtypes
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    print(f"\n🔢  Numerical columns   ({len(num_cols)}): {num_cols}")
    print(f"🏷️   Categorical columns ({len(cat_cols)}): {cat_cols}")

    # Numerical sub-pipeline
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    # Categorical sub-pipeline
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # Combine both sub-pipelines into one transformer
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ])

    return preprocessor


# ---------------------------------------------------------------------------
# 6.  Build model Pipelines  (preprocessor + classifier in one object)
# ---------------------------------------------------------------------------
def build_model_pipelines(preprocessor: ColumnTransformer) -> dict:
    """
    Wrap each classifier with the preprocessor inside a single Pipeline.

    What is a Pipeline?
    -------------------
    A Pipeline chains steps so that calling pipeline.fit(X_train, y_train)
    automatically:
        1. Fits the preprocessor on X_train  (learns scaling stats,
           category lists — from training data ONLY)
        2. Transforms X_train
        3. Trains the classifier on the transformed data

    And calling pipeline.predict(X_new) automatically:
        1. Transforms X_new using the already-fitted preprocessor
        2. Returns predictions from the trained classifier

    This guarantees the preprocessor is ALWAYS fitted on training data only,
    no matter how the pipeline is used later.

    Models
    ------
    Logistic Regression
        A simple, fast, and interpretable model.
        It draws a straight decision boundary — like a weighted sum of
        features mapped through a probability function.
        max_iter=1000 → allow more iterations to reach convergence.

    Decision Tree
        Learns a series of if/else rules (like a flowchart).
        Easy for humans to interpret.  Can overfit if too deep.
        max_depth=5 → limit tree depth to reduce overfitting.

    Random Forest
        Builds many Decision Trees on random subsets of data and
        features, then combines their votes.
        Usually more accurate than a single tree.
        n_estimators=100 → build 100 trees and average their results.

    Support Vector Machine (SVM)
        Finds the widest possible margin between classes.
        probability=True → allows predict_proba() for ROC-AUC scoring.
        kernel='rbf'     → Radial Basis Function — handles non-linear
                           decision boundaries.

    All use random_state=42 (where applicable) for reproducibility.

    Parameters
    ----------
    preprocessor : ColumnTransformer  — the UNFITTED preprocessor from
                   build_preprocessor(); each Pipeline gets its own
                   independent copy so fitting one does not affect another.

    Returns
    -------
    dict  —  { 'Model Name': Pipeline, ... }
    """
    from sklearn.utils import clone
    # clone() creates a fresh, unfitted copy of the preprocessor for each
    # pipeline so they are all completely independent.

    pipelines = {
        "Logistic Regression": Pipeline([
            ("preprocessor", clone(preprocessor)),
            # preprocessor: fit on X_train only, then transform
            ("classifier",   LogisticRegression(
                max_iter=1000,          # allow enough iterations to converge
                random_state=42,
                class_weight="balanced",
                # class_weight='balanced' adjusts for the ~26%/74% imbalance
                # so the model doesn't just learn to predict 'No Churn' for everyone
            )),
        ]),

        "Decision Tree": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier",   DecisionTreeClassifier(
                max_depth=5,            # limit tree depth to avoid memorising training data
                random_state=42,
                class_weight="balanced",
            )),
        ]),

        "Random Forest": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier",   RandomForestClassifier(
                n_estimators=100,       # build 100 trees and average their predictions
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,              # use all available CPU cores to speed up training
            )),
        ]),

        "SVM": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier",   SVC(
                kernel="rbf",           # Radial Basis Function — handles non-linear patterns
                probability=True,       # needed to compute ROC-AUC score
                random_state=42,
                class_weight="balanced",
            )),
        ]),
    }

    print(f"\n🔧  Built {len(pipelines)} model pipelines:")
    for name in pipelines:
        print(f"    • {name}")
    return pipelines


# ---------------------------------------------------------------------------
# 7.  Train all pipelines and evaluate on the test set
# ---------------------------------------------------------------------------
def train_and_evaluate(
    pipelines: dict,
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame,
    y_train: pd.Series,
    y_test:  pd.Series,
) -> pd.DataFrame:
    """
    Fit each pipeline on the training set, then evaluate on the test set.

    ⚠️  Anti-leakage guarantee
    --------------------------
    pipeline.fit(X_train, y_train) fits the preprocessor ONLY on X_train.
    pipeline.predict(X_test) applies those same fitted statistics to X_test
    — no test information ever flows back into training.

    Metrics computed
    ----------------
    Accuracy   — out of all predictions, what fraction were correct?
                 (misleading for imbalanced data — a model that always
                  predicts 'No Churn' would be ~74% accurate but useless)

    Precision  — of all customers predicted to churn, what fraction
                 actually did?
                 (low precision = too many false alarms)

    Recall     — of all customers who actually churned, what fraction
                 did we catch?
                 (low recall = missing real churners — costly for business)

    F1-score   — harmonic mean of precision and recall; a single balanced
                 metric that handles imbalanced classes well

    ROC-AUC    — Area Under the ROC Curve; measures how well the model
                 ranks churners above non-churners across all thresholds.
                 0.5 = random guessing, 1.0 = perfect.
                 Best single metric for imbalanced binary classification.

    5-Fold CV  — Cross-validation trains and tests on 5 different splits
                 of the training data to give a more stable accuracy
                 estimate than a single split.

    Parameters
    ----------
    pipelines       : dict  — { name: Pipeline }
    X_train, X_test : pd.DataFrame
    y_train, y_test : pd.Series

    Returns
    -------
    pd.DataFrame  — comparison table with one row per model
    """
    results = []

    for name, pipeline in pipelines.items():
        print(f"\n{'─' * 55}")
        print(f"  Training: {name}")
        print(f"{'─' * 55}")

        # --- FIT on training data only ---
        # The pipeline internally:
        #   1. fits preprocessor on X_train (learns mean, std, categories)
        #   2. transforms X_train
        #   3. trains the classifier on the transformed training data
        pipeline.fit(X_train, y_train)
        print(f"  ✅  Fit complete.")

        # --- PREDICT on the held-out test set ---
        # The pipeline internally:
        #   1. transforms X_test using the ALREADY-FITTED preprocessor
        #      (uses the same mean, std, categories learned from training)
        #   2. returns predictions from the trained classifier
        y_pred       = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        # predict_proba returns [[p_no_churn, p_churn], ...]
        # we take column index 1 to get P(churn) for each customer

        # --- Compute metrics ---
        acc       = accuracy_score (y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall    = recall_score   (y_test, y_pred, zero_division=0)
        f1        = f1_score       (y_test, y_pred, zero_division=0)
        roc_auc   = roc_auc_score  (y_test, y_pred_proba)

        # --- 5-Fold Cross-Validation on training data ---
        # This trains and validates 5 times on different portions of the
        # training set, giving a more robust accuracy estimate.
        # We use a fresh clone so the final fitted pipeline above is preserved.
        from sklearn.utils import clone as _clone
        cv_scores = cross_val_score(
            _clone(pipeline),           # fresh copy — do not alter the fitted one
            X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="roc_auc",
            n_jobs=-1,
        )
        cv_mean = cv_scores.mean()
        cv_std  = cv_scores.std()

        # --- Print detailed report ---
        print(f"\n  Test-set metrics:")
        print(f"    Accuracy   : {acc:.4f}")
        print(f"    Precision  : {precision:.4f}  "
              "(of predicted churners, how many actually churned)")
        print(f"    Recall     : {recall:.4f}  "
              "(of actual churners, how many did we catch)")
        print(f"    F1-score   : {f1:.4f}  "
              "(balance of precision and recall)")
        print(f"    ROC-AUC    : {roc_auc:.4f}  "
              "(1.0 = perfect, 0.5 = random)")
        print(f"\n  Cross-validation ROC-AUC (5-fold on train):")
        print(f"    Mean ± Std : {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"\n  Classification report (test set):")
        print(classification_report(y_test, y_pred,
                                    target_names=["No Churn", "Churn"],
                                    zero_division=0))

        results.append({
            "Model":        name,
            "Accuracy":     round(acc,       4),
            "Precision":    round(precision,  4),
            "Recall":       round(recall,     4),
            "F1-score":     round(f1,         4),
            "ROC-AUC":      round(roc_auc,    4),
            "CV ROC-AUC":   round(cv_mean,    4),
            "CV Std":       round(cv_std,     4),
        })

    # Build a comparison DataFrame sorted by ROC-AUC descending
    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    results_df = results_df.reset_index(drop=True)
    return results_df


# ---------------------------------------------------------------------------
# 8.  Save trained pipelines
# ---------------------------------------------------------------------------
def save_pipelines(pipelines: dict, model_dir: str = MODEL_DIR) -> None:
    """
    Persist every fitted pipeline to disk as a .joblib file.

    Each file contains the full pipeline: fitted preprocessor + trained
    classifier.  Loading one file is all you need to make predictions on
    completely new raw customer data.

    Why .joblib?
    ------------
    joblib is faster and more memory-efficient than Python's built-in
    pickle for objects that contain large NumPy arrays (like scalers and
    fitted models).  It is the format recommended by scikit-learn.

    Files written
    -------------
    models/logistic_regression.joblib
    models/decision_tree.joblib
    models/random_forest.joblib
    models/svm.joblib

    Parameters
    ----------
    pipelines  : dict   — { 'Model Name': fitted Pipeline }
    model_dir  : str    — destination folder (default 'models/')
    """
    # Map display names to safe filenames
    name_to_file = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree":        "decision_tree.joblib",
        "Random Forest":        "random_forest.joblib",
        "SVM":                  "svm.joblib",
    }

    print(f"\n💾  Saving pipelines to {model_dir}/")
    for name, pipeline in pipelines.items():
        filename = name_to_file.get(name, name.lower().replace(" ", "_") + ".joblib")
        filepath = os.path.join(model_dir, filename)
        joblib.dump(pipeline, filepath)
        size_kb = os.path.getsize(filepath) / 1024
        print(f"    ✔  {filename}  ({size_kb:.0f} KB)")


# ---------------------------------------------------------------------------
# 9.  Identify the best model
# ---------------------------------------------------------------------------
def identify_best_model(results_df: pd.DataFrame) -> str:
    """
    Return the name of the model with the highest ROC-AUC on the test set.

    We use ROC-AUC as the primary ranking metric because:
      • It is threshold-independent (works at all decision cut-offs).
      • It is robust to class imbalance.
      • It directly measures the model's ability to distinguish churners
        from non-churners, which is the core business objective.

    Parameters
    ----------
    results_df : pd.DataFrame  — output of train_and_evaluate()

    Returns
    -------
    str  — name of the best model
    """
    best = results_df.iloc[0]  # already sorted descending by ROC-AUC
    print(f"\n🏆  Best model by ROC-AUC: {best['Model']}")
    print(f"    ROC-AUC  : {best['ROC-AUC']}")
    print(f"    F1-score : {best['F1-score']}")
    print(f"    Recall   : {best['Recall']}  "
          "(fraction of actual churners caught)")
    return best["Model"]


# ---------------------------------------------------------------------------
# 10.  Main — orchestrates all steps
# ---------------------------------------------------------------------------
def main():
    """
    Run the full model training workflow from raw data to saved pipelines.

    Order of operations
    -------------------
    1.  Load raw CSV
    2.  Clean + encode → X, y
    3.  Stratified 80/20 split  (test set locked away until evaluation)
    4.  Build unfitted preprocessor
    5.  Build four Pipelines (preprocessor + classifier per model)
    6.  Train each pipeline on X_train only
    7.  Evaluate each pipeline on X_test  (no leakage)
    8.  Print comparison table
    9.  Save all fitted pipelines to models/
    10. Announce the best model
    """
    print("=" * 60)
    print("  Customer Churn Prediction — Model Training")
    print("=" * 60)

    # Step 1 — Load
    df = load_data(RAW_PATH)

    # Step 2 — Clean + encode
    X, y = prepare_data(df)

    # Step 3 — Split  (test set is now sealed until step 7)
    X_train, X_test, y_train, y_test = split(X, y)

    # Step 4 — Build preprocessor  (unfitted — will be fitted per pipeline)
    preprocessor = build_preprocessor(X_train)

    # Step 5 — Build Pipelines
    pipelines = build_model_pipelines(preprocessor)

    # Steps 6 & 7 — Train then evaluate each pipeline
    print("\n" + "=" * 60)
    print("  Training & Evaluating Models")
    print("=" * 60)
    results_df = train_and_evaluate(pipelines, X_train, X_test, y_train, y_test)

    # Step 8 — Print comparison table
    print("\n" + "=" * 60)
    print("  Model Comparison (sorted by ROC-AUC, highest first)")
    print("=" * 60)
    print(results_df.to_string(index=False))

    # Step 9 — Save all fitted pipelines
    save_pipelines(pipelines)

    # Step 10 — Announce best model
    best_name = identify_best_model(results_df)

    # Save the best model name to a text file so other scripts can read it
    best_path = os.path.join(MODEL_DIR, "best_model.txt")
    with open(best_path, "w") as f:
        f.write(best_name)
    print(f"    Best model name saved → {best_path}")

    print("\n" + "=" * 60)
    print("  ✅  Training complete!")
    print("  Next step → open notebooks/05_model_evaluation.ipynb")
    print("           or run:  streamlit run app/app.py")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Runs only when you execute this file directly:
    #     py src/train.py
    # Importing train.py from another script does NOT trigger main().
    main()
