"""
preprocessing.py
================
Loads the raw Telco Customer Churn dataset, cleans it, builds a
scikit-learn preprocessing Pipeline, splits the data into training and
test sets, and saves everything needed for model training.

What this script does, step by step:
  1. Load  – read the raw CSV (never modify it)
  2. Clean – fix TotalCharges dtype, drop blank rows, remove customerID
  3. Encode target – convert Churn (Yes/No) to 1/0
  4. Split – 80 % train, 20 % test  (random_state=42 for reproducibility)
  5. Build preprocessor – StandardScaler for numbers,
                           OneHotEncoder for categories
     *** Fit ONLY on training data to prevent data leakage ***
  6. Transform – apply the fitted preprocessor to both train and test
  7. Save – write processed arrays and the fitted preprocessor to disk

Run from the project root:
    py src/preprocessing.py
"""

# ---------------------------------------------------------------------------
# 0.  Imports
# ---------------------------------------------------------------------------
import os
import pandas as pd
import numpy as np
import joblib

# sklearn helpers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


# ---------------------------------------------------------------------------
# 1.  Paths  (all relative to project root)
# ---------------------------------------------------------------------------
# RAW_PATH  → where to read from  (never written to)
# OUT_DIR   → where to write processed files
# MODEL_DIR → where to save the fitted preprocessor

RAW_PATH  = os.path.join("data", "raw", "Telco-Customer-Churn.txt")
OUT_DIR   = os.path.join("data", "processed")
MODEL_DIR = "models"

# Create output folders if they don't already exist
os.makedirs(OUT_DIR,   exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 2.  Load raw data
# ---------------------------------------------------------------------------
def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw CSV into a pandas DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the CSV file (the .txt file is standard CSV format).

    Returns
    -------
    pd.DataFrame
        Unmodified DataFrame exactly as it appears on disk.

    Raises
    ------
    FileNotFoundError
        With a helpful message if the file is missing.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n❌  Raw data file not found at: {filepath}\n"
            "    → Download the IBM Telco Customer Churn CSV from Kaggle.\n"
            "    → Rename it to 'Telco-Customer-Churn.txt'.\n"
            "    → Place it inside the data/raw/ folder."
        )
    df = pd.read_csv(filepath)
    print(f"✅  Raw data loaded  →  {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 3.  Clean data
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix known data-quality issues **without** touching the raw file.

    Steps
    -----
    1. Convert TotalCharges from text to float.
       The column is read as 'object' because ~11 rows contain a blank
       space (' ') instead of a number.  pd.to_numeric turns those
       blank spaces into NaN so we can handle them properly.

    2. Drop rows where TotalCharges became NaN.
       These are customers with tenure=0 who have never been billed.
       Dropping them (11 rows out of 7 043) is safe.

    3. Remove the customerID column.
       It is a random ID string — it has zero predictive value and
       would only confuse the model.

    Parameters
    ----------
    df : pd.DataFrame
        The raw DataFrame returned by load_raw_data().

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.  The original df is NOT modified.
    """
    # Work on a copy so the caller's DataFrame stays unchanged
    df = df.copy()

    # --- Step 1: Fix TotalCharges dtype ---
    # errors='coerce' means "if a value cannot be converted to a number,
    # replace it with NaN instead of raising an error"
    before = len(df)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # --- Step 2: Drop rows with NaN TotalCharges ---
    df.dropna(subset=["TotalCharges"], inplace=True)
    dropped = before - len(df)
    print(f"🧹  TotalCharges fixed.  Dropped {dropped} blank row(s).")

    # --- Step 3: Remove customerID ---
    # axis=1 means "drop a column" (axis=0 would drop a row)
    df.drop(columns=["customerID"], inplace=True)
    print(f"🧹  customerID removed.  Shape now: {df.shape}")

    return df


# ---------------------------------------------------------------------------
# 4.  Encode the target column  (Churn)
# ---------------------------------------------------------------------------
def encode_target(df: pd.DataFrame, target_col: str = "Churn") -> pd.DataFrame:
    """
    Convert the Churn column from text labels to integers.

        Yes  →  1   (customer churned)
        No   →  0   (customer stayed)

    Parameters
    ----------
    df         : pd.DataFrame  –  cleaned DataFrame
    target_col : str           –  name of the target column (default 'Churn')

    Returns
    -------
    pd.DataFrame
        DataFrame with Churn as 0 / 1 integers.
    """
    df = df.copy()
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col])
    # LabelEncoder sorts labels alphabetically:  No→0, Yes→1  ✓
    print(f"🎯  Target '{target_col}' encoded  →  No=0, Yes=1")
    print(f"    Class counts:\n{df[target_col].value_counts().to_string()}")
    return df


# ---------------------------------------------------------------------------
# 5.  Split features and target, then train / test split
# ---------------------------------------------------------------------------
def split_data(
    df: pd.DataFrame,
    target_col: str = "Churn",
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    Separate the target column from the input features, then split
    into training and test sets.

    Why 80/20?
        A common starting point.  80 % gives the model enough examples
        to learn from; 20 % gives us a fair, unseen sample for evaluation.

    Why random_state=42?
        Setting a seed makes the split reproducible — you will always
        get the same rows in train and test, so results are comparable.

    Parameters
    ----------
    df           : pd.DataFrame
    target_col   : str    – column to predict (default 'Churn')
    test_size    : float  – fraction of data for the test set (default 0.20)
    random_state : int    – seed for reproducibility (default 42)

    Returns
    -------
    X_train, X_test : pd.DataFrame  – feature matrices
    y_train, y_test : pd.Series     – target vectors
    """
    X = df.drop(columns=[target_col])   # all columns except Churn
    y = df[target_col]                  # only the Churn column

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
        # stratify=y  → keep the same churn ratio in both splits
        # (important because our dataset is imbalanced ~26 % churn)
    )

    print(f"\n✂️   Train/test split  (random_state={random_state}, stratify=Churn)")
    print(f"    X_train : {X_train.shape}   y_train : {y_train.shape}")
    print(f"    X_test  : {X_test.shape}    y_test  : {y_test.shape}")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 6.  Identify numerical and categorical columns
# ---------------------------------------------------------------------------
def get_column_groups(X: pd.DataFrame):
    """
    Automatically separate columns into two groups:
      - numerical   → columns with int or float dtype
      - categorical → columns with object (text) dtype

    We detect column types from the DataFrame so the function still
    works if columns are added or removed upstream.

    Parameters
    ----------
    X : pd.DataFrame  –  feature matrix (no target column)

    Returns
    -------
    numerical_cols   : list[str]
    categorical_cols : list[str]
    """
    numerical_cols   = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    print(f"\n🔢  Numerical columns   ({len(numerical_cols)}): {numerical_cols}")
    print(f"🏷️   Categorical columns ({len(categorical_cols)}): {categorical_cols}")
    return numerical_cols, categorical_cols


# ---------------------------------------------------------------------------
# 7.  Build the scikit-learn preprocessing Pipeline
# ---------------------------------------------------------------------------
def build_preprocessor(numerical_cols: list, categorical_cols: list) -> ColumnTransformer:
    """
    Construct a ColumnTransformer that applies different transformations
    to numerical and categorical columns.

    What is a Pipeline?
    -------------------
    A Pipeline chains multiple steps so you can apply them in order with
    a single call to .fit() or .transform().  It also makes sure the same
    steps run on new data at prediction time.

    What is a ColumnTransformer?
    ----------------------------
    It lets us apply *different* Pipelines to *different* columns in one go.
    Think of it as saying:
        "Apply Pipeline A to these columns, Pipeline B to those columns."

    Numerical Pipeline (applied to tenure, MonthlyCharges, TotalCharges, SeniorCitizen):
        Step 1 – SimpleImputer(strategy='median')
            Fill any remaining NaN with the column median.
            (Defensive — there should be none after clean_data, but good practice.)
        Step 2 – StandardScaler
            Rescale values so the mean = 0 and std = 1.
            Why? Algorithms like Logistic Regression are sensitive to the
            scale of features.  tenure (0-72) and MonthlyCharges (18-119)
            are on very different scales; scaling puts them on equal footing.

    Categorical Pipeline (applied to all object columns):
        Step 1 – SimpleImputer(strategy='most_frequent')
            Fill any NaN with the most common value.
        Step 2 – OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            Convert each category to a column of 0s and 1s.
            Example:  Contract 'Month-to-month' → [1, 0, 0]
                      Contract 'One year'       → [0, 1, 0]
                      Contract 'Two year'       → [0, 0, 1]
            handle_unknown='ignore' prevents crashes if the test set contains
            a category value not seen during training.
            sparse_output=False returns a plain NumPy array (easier to inspect).

    Parameters
    ----------
    numerical_cols   : list[str]
    categorical_cols : list[str]

    Returns
    -------
    ColumnTransformer  –  not yet fitted; call .fit_transform() on training data
    """

    # --- Numerical sub-pipeline ---
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        # Imputer fills NaN with the median value of that column
        ("scaler",  StandardScaler()),
        # Scaler standardises values: (x - mean) / std
    ])

    # --- Categorical sub-pipeline ---
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # Fill NaN with the most common category in that column
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        # Convert text categories → binary (0/1) columns
    ])

    # --- Combine into one ColumnTransformer ---
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline,   numerical_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])
    # remainder='drop' (default) silently ignores any column not listed above

    print("\n🔧  Preprocessor built:")
    print("    Numerical   → SimpleImputer(median)  + StandardScaler")
    print("    Categorical → SimpleImputer(mode)    + OneHotEncoder")
    return preprocessor


# ---------------------------------------------------------------------------
# 8.  Fit on train, transform train + test  (prevents data leakage)
# ---------------------------------------------------------------------------
def fit_and_transform(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
):
    """
    Fit the preprocessor **only** on training data, then use that
    fitted preprocessor to transform both training and test data.

    ⚠️  Why does the fit order matter?  (Data Leakage)
    --------------------------------------------------
    If we called .fit() on the full dataset before splitting, the scaler
    and encoder would have 'seen' the test rows.  For example:
      • The mean and std used by StandardScaler would include test values.
      • The list of known categories in OneHotEncoder would include test ones.
    This means the model would indirectly learn from the test set during
    training — giving misleadingly good evaluation scores.

    The correct pattern:
        preprocessor.fit_transform(X_train)   ← learns statistics from train only
        preprocessor.transform(X_test)        ← applies those same statistics

    Parameters
    ----------
    preprocessor : ColumnTransformer  –  built by build_preprocessor(), not yet fitted
    X_train      : pd.DataFrame
    X_test       : pd.DataFrame

    Returns
    -------
    X_train_processed : np.ndarray
    X_test_processed  : np.ndarray
    preprocessor      : ColumnTransformer  (now fitted, ready to save)
    """
    print("\n⚙️   Fitting preprocessor on training data only …")

    # fit_transform: learn statistics + transform in one step (train only)
    X_train_processed = preprocessor.fit_transform(X_train)

    # transform: apply the already-fitted statistics (no new learning)
    X_test_processed  = preprocessor.transform(X_test)

    print(f"✅  X_train_processed shape : {X_train_processed.shape}")
    print(f"✅  X_test_processed shape  : {X_test_processed.shape}")
    return X_train_processed, X_test_processed, preprocessor


# ---------------------------------------------------------------------------
# 9.  Retrieve feature names after encoding
# ---------------------------------------------------------------------------
def get_feature_names(
    preprocessor: ColumnTransformer,
    numerical_cols: list,
    categorical_cols: list,
) -> list:
    """
    Build a human-readable list of column names for the processed arrays.

    After OneHotEncoding, 'Contract' (3 categories) becomes three columns:
        Contract_Month-to-month, Contract_One year, Contract_Two year
    This function collects all such names so we can label DataFrames properly.

    Parameters
    ----------
    preprocessor     : fitted ColumnTransformer
    numerical_cols   : list[str]
    categorical_cols : list[str]

    Returns
    -------
    list[str]  –  one name per column in the processed arrays
    """
    # Numerical column names are unchanged
    num_names = numerical_cols

    # OneHotEncoder generates names like 'gender_Male', 'gender_Female'
    ohe = preprocessor.named_transformers_["cat"]["encoder"]
    cat_names = ohe.get_feature_names_out(categorical_cols).tolist()

    all_names = num_names + cat_names
    print(f"\n📋  Total features after encoding: {len(all_names)}")
    return all_names


# ---------------------------------------------------------------------------
# 10.  Save processed data and fitted preprocessor
# ---------------------------------------------------------------------------
def save_outputs(
    X_train_processed: np.ndarray,
    X_test_processed:  np.ndarray,
    y_train: pd.Series,
    y_test:  pd.Series,
    feature_names: list,
    preprocessor: ColumnTransformer,
    out_dir:   str = OUT_DIR,
    model_dir: str = MODEL_DIR,
) -> None:
    """
    Persist all outputs to disk so downstream scripts (model training,
    the Streamlit app) can load them without re-running preprocessing.

    Files written
    -------------
    data/processed/
        X_train.csv  –  processed training features (with column names)
        X_test.csv   –  processed test features
        y_train.csv  –  training labels (0/1)
        y_test.csv   –  test labels (0/1)

    models/
        preprocessor.joblib  –  the fitted ColumnTransformer

    Why .joblib instead of .pkl?
        joblib is faster and more memory-efficient than pickle for
        objects that contain large NumPy arrays (like scalers).

    Parameters
    ----------
    X_train_processed  : np.ndarray
    X_test_processed   : np.ndarray
    y_train            : pd.Series
    y_test             : pd.Series
    feature_names      : list[str]  –  column names for X CSVs
    preprocessor       : fitted ColumnTransformer
    out_dir            : str        –  folder for CSV files
    model_dir          : str        –  folder for the .joblib file
    """
    # --- Save feature matrices as DataFrames so CSV headers are readable ---
    pd.DataFrame(X_train_processed, columns=feature_names).to_csv(
        os.path.join(out_dir, "X_train.csv"), index=False
    )
    pd.DataFrame(X_test_processed, columns=feature_names).to_csv(
        os.path.join(out_dir, "X_test.csv"), index=False
    )

    # --- Save target vectors ---
    y_train.reset_index(drop=True).to_csv(
        os.path.join(out_dir, "y_train.csv"), index=False, header=True
    )
    y_test.reset_index(drop=True).to_csv(
        os.path.join(out_dir, "y_test.csv"), index=False, header=True
    )

    # --- Save fitted preprocessor ---
    preprocessor_path = os.path.join(model_dir, "preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)

    print(f"\n💾  Saved to {out_dir}/")
    print(f"      X_train.csv  {X_train_processed.shape}")
    print(f"      X_test.csv   {X_test_processed.shape}")
    print(f"      y_train.csv  {y_train.shape}")
    print(f"      y_test.csv   {y_test.shape}")
    print(f"💾  Preprocessor saved → {preprocessor_path}")


# ---------------------------------------------------------------------------
# 11.  Main  –  runs all steps in order
# ---------------------------------------------------------------------------
def main():
    """
    Orchestrates all preprocessing steps.

    Call this function (or run the script directly) to execute the full
    preprocessing pipeline from raw CSV to saved train/test splits.
    """
    print("=" * 60)
    print("  Customer Churn Prediction — Preprocessing Pipeline")
    print("=" * 60)

    # Step 1: Load
    df = load_raw_data(RAW_PATH)

    # Step 2: Clean  (never modifies the raw file)
    df = clean_data(df)

    # Step 3: Encode target  (Churn: Yes→1, No→0)
    df = encode_target(df, target_col="Churn")

    # Step 4: Split  (before fitting the preprocessor!)
    X_train, X_test, y_train, y_test = split_data(df, target_col="Churn")

    # Step 5: Identify column types
    numerical_cols, categorical_cols = get_column_groups(X_train)

    # Step 6: Build preprocessor  (not fitted yet)
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)

    # Step 7: Fit on train only, then transform both sets
    X_train_p, X_test_p, preprocessor = fit_and_transform(
        preprocessor, X_train, X_test
    )

    # Step 8: Get readable feature names
    feature_names = get_feature_names(preprocessor, numerical_cols, categorical_cols)

    # Step 9: Save everything
    save_outputs(X_train_p, X_test_p, y_train, y_test, feature_names, preprocessor)

    print("\n" + "=" * 60)
    print("  ✅  Preprocessing complete!")
    print("  Next step → run src/model_training.py")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # This block only runs when you execute the script directly:
    #     py src/preprocessing.py
    # It does NOT run when another script imports from this file.
    main()
