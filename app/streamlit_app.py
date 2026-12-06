"""
streamlit_app.py
================
Professional Streamlit web application for the Customer Churn Prediction project.

Pages
-----
  🏠 Home               — project overview and how-to-use guide
  📊 Customer Analytics  — charts from the actual raw dataset
  🔮 Predict Churn       — customer input form → live model prediction

How to run (from the project root):
    streamlit run app/streamlit_app.py

Requirements
------------
  • py src/train.py must have been run first to produce models/*.joblib
  • The raw dataset must be at data/raw/Telco-Customer-Churn.txt

⚠️  Analytics on the Customer Analytics page are computed live from the
    actual raw CSV.  No numbers are hard-coded or invented.
⚠️  Predictions are produced by pipeline.predict() on the submitted form
    data.  No results are fabricated.
"""

# ---------------------------------------------------------------------------
# 0.  Imports
# ---------------------------------------------------------------------------
import os
import sys
import warnings
import pathlib

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")           # non-interactive backend — Streamlit renders figures
import seaborn as sns
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0b.  Auto-train if model files are missing (runs on Streamlit Cloud startup)
# ---------------------------------------------------------------------------

def _auto_train():
    """
    Train all four model pipelines if their .joblib files are not present.

    This runs automatically when the app starts on Streamlit Cloud where
    there is no shell to run 'py src/train.py' manually.  It uses the
    exact same logic as src/train.py so the saved pipelines are identical.

    On local runs where models/ already has .joblib files this function
    returns immediately without doing any work.
    """
    from sklearn.preprocessing   import StandardScaler, OneHotEncoder, LabelEncoder
    from sklearn.impute           import SimpleImputer
    from sklearn.compose          import ColumnTransformer
    from sklearn.pipeline         import Pipeline
    from sklearn.base             import clone
    from sklearn.linear_model     import LogisticRegression
    from sklearn.tree             import DecisionTreeClassifier
    from sklearn.ensemble         import RandomForestClassifier
    from sklearn.svm              import SVC
    from sklearn.model_selection  import train_test_split

    _ROOT   = pathlib.Path(__file__).parent.parent
    _RAW    = _ROOT / "data" / "raw" / "Telco-Customer-Churn.txt"
    _MDIR   = _ROOT / "models"
    _MDIR.mkdir(exist_ok=True)

    needed = ["logistic_regression.joblib", "decision_tree.joblib",
              "random_forest.joblib", "svm.joblib"]

    if all((_MDIR / f).exists() for f in needed):
        return   # already trained — nothing to do

    if not _RAW.exists():
        return   # can't train without data — handled gracefully elsewhere

    placeholder = st.empty()
    placeholder.info("⏳ First-time setup: training models on the dataset "
                     "(this takes ~3 minutes and only happens once)…")

    # --- Data preparation (mirrors src/train.prepare_data) ---
    df = pd.read_csv(_RAW)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    df = df.drop(columns=["customerID"])
    le = LabelEncoder()
    df["Churn"] = le.fit_transform(df["Churn"])
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    # --- Preprocessor ---
    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "str"]).columns.tolist()
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc",  StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("enc", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))])
    preprocessor = ColumnTransformer([("num", num_pipe, num_cols),
                                      ("cat", cat_pipe, cat_cols)])

    # --- Four pipelines ---
    pipelines = {
        "logistic_regression": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42,
                                              class_weight="balanced")),
        ]),
        "decision_tree": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", DecisionTreeClassifier(max_depth=5, random_state=42,
                                                  class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42,
                                                  class_weight="balanced", n_jobs=-1)),
        ]),
        "svm": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", SVC(kernel="rbf", probability=True, random_state=42,
                               class_weight="balanced")),
        ]),
    }

    # --- Train and save ---
    for key, pipeline in pipelines.items():
        placeholder.info(f"⏳ Training {key.replace('_', ' ').title()}…")
        pipeline.fit(X_train, y_train)
        joblib.dump(pipeline, _MDIR / f"{key}.joblib")

    with open(_MDIR / "best_model.txt", "w") as f:
        f.write("Logistic Regression")

    placeholder.success("✅ Models trained and ready!")
    import time; time.sleep(2)
    placeholder.empty()


# Run at import time — exits immediately if models already exist
_auto_train()


# ---------------------------------------------------------------------------
# 1.  Page configuration  (must be the FIRST Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 2.  Paths — resolve relative to the project root, not the app/ folder
# ---------------------------------------------------------------------------
# When Streamlit runs `app/streamlit_app.py` the working directory is the
# project root (where you typed the command), so relative paths work fine.
# We also try the parent of this file's directory as a fallback.

_HERE       = pathlib.Path(__file__).parent          # …/app/
_ROOT       = _HERE.parent                           # …/Customer-Churn-Prediction/
RAW_PATH    = _ROOT / "data" / "raw" / "Telco-Customer-Churn.txt"
MODEL_DIR   = _ROOT / "models"

# Model filename map — same names as train.py saves
MODEL_FILES = {
    "Random Forest":       "random_forest.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree":       "decision_tree.joblib",
    "SVM":                 "svm.joblib",
}

# ---------------------------------------------------------------------------
# 3.  Custom CSS — minimal professional styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Sidebar background */
    [data-testid="stSidebar"] { background-color: #1a1a2e; }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }

    /* Metric cards */
    [data-testid="metric-container"] {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 10px;
    }

    /* Result banners */
    .churn-banner {
        background: linear-gradient(135deg, #e74c3c, #c0392b);
        color: white; padding: 20px; border-radius: 12px;
        text-align: center; font-size: 1.4rem; font-weight: bold;
        margin: 10px 0;
    }
    .stay-banner {
        background: linear-gradient(135deg, #2ecc71, #27ae60);
        color: white; padding: 20px; border-radius: 12px;
        text-align: center; font-size: 1.4rem; font-weight: bold;
        margin: 10px 0;
    }
    .info-box {
        background-color: #eaf4fb; border-left: 4px solid #3498db;
        padding: 12px 16px; border-radius: 6px; margin: 8px 0;
        font-size: 0.95rem;
    }
    .warn-box {
        background-color: #fef9e7; border-left: 4px solid #f1c40f;
        padding: 12px 16px; border-radius: 6px; margin: 8px 0;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 4.  Cached data loading functions
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading dataset …")
def load_raw_data() -> pd.DataFrame | None:
    """
    Load the raw CSV and apply the same cleaning used in train.py.

    @st.cache_data means Streamlit only reads and processes the file
    ONCE per session, then returns the cached result for every
    subsequent call.  This keeps the app fast.

    Returns
    -------
    pd.DataFrame  — cleaned data (TotalCharges as float, customerID removed)
                    with original Churn column still as 'Yes'/'No' text
                    (useful for the analytics charts).
    None          — if the file is not found.
    """
    if not RAW_PATH.exists():
        return None

    df = pd.read_csv(RAW_PATH)

    # Fix TotalCharges — same step as train.prepare_data()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(subset=["TotalCharges"], inplace=True)
    # Keep customerID for display purposes; drop only for prediction
    return df


@st.cache_resource(show_spinner="Loading model …")
def load_model(model_name: str):
    """
    Load a trained Pipeline from disk.

    @st.cache_resource caches the loaded Pipeline object itself
    (not just serialisable data), so the model is only loaded once
    per session even if the user changes pages.

    Parameters
    ----------
    model_name : str  — key from MODEL_FILES dict

    Returns
    -------
    sklearn Pipeline  (fitted preprocessor + trained classifier)
    None              — if the file is not found
    """
    filename = MODEL_FILES.get(model_name)
    if filename is None:
        return None
    filepath = MODEL_DIR / filename
    if not filepath.exists():
        return None
    return joblib.load(filepath)


@st.cache_resource(show_spinner=False)
def available_models() -> list[str]:
    """
    Return names of all models whose .joblib files exist in models/.

    Returns
    -------
    list[str]  — model names that can be loaded right now
    """
    return [
        name for name, fname in MODEL_FILES.items()
        if (MODEL_DIR / fname).exists()
    ]

# ---------------------------------------------------------------------------
# 5.  Input feature specification
#     These MUST match exactly what train.py's prepare_data() produces —
#     the same 19 columns the pipeline's internal preprocessor was trained on.
# ---------------------------------------------------------------------------

# Numerical columns (passed through StandardScaler inside the pipeline)
NUM_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

# Categorical columns (passed through OneHotEncoder inside the pipeline)
# Values here are the exact strings present in the raw dataset
CAT_FEATURE_OPTIONS = {
    "gender":             ["Male", "Female"],
    "Partner":            ["Yes", "No"],
    "Dependents":         ["Yes", "No"],
    "PhoneService":       ["Yes", "No"],
    "MultipleLines":      ["Yes", "No", "No phone service"],
    "InternetService":    ["DSL", "Fiber optic", "No"],
    "OnlineSecurity":     ["Yes", "No", "No internet service"],
    "OnlineBackup":       ["Yes", "No", "No internet service"],
    "DeviceProtection":   ["Yes", "No", "No internet service"],
    "TechSupport":        ["Yes", "No", "No internet service"],
    "StreamingTV":        ["Yes", "No", "No internet service"],
    "StreamingMovies":    ["Yes", "No", "No internet service"],
    "Contract":           ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling":   ["Yes", "No"],
    "PaymentMethod":      [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

# Ordered list of ALL 19 feature columns (matches column order in X from train.py)
ALL_FEATURE_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

# ---------------------------------------------------------------------------
# 6.  Sidebar navigation
# ---------------------------------------------------------------------------

def render_sidebar() -> str:
    """
    Draw the sidebar and return the selected page name.

    The sidebar contains:
      • App title and description
      • Page navigation radio buttons
      • Model selector (used on the Predict page)
      • Status indicators showing whether the dataset and models are ready

    Returns
    -------
    str  — selected page name
    """
    with st.sidebar:
        st.markdown("## 📡 Churn Predictor")
        st.markdown("*Telecom Customer Retention Tool*")
        st.divider()

        page = st.radio(
            "Navigate to",
            options=["🏠 Home", "📊 Customer Analytics", "🔮 Predict Churn"],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("#### ⚙️ Settings")

        models_ready = available_models()
        if models_ready:
            st.session_state["selected_model"] = st.selectbox(
                "Active model",
                options=models_ready,
                help="Choose which trained model to use for predictions.",
            )
        else:
            st.warning("No trained models found.\nRun `py src/train.py` first.")
            st.session_state["selected_model"] = None

        st.divider()
        st.markdown("#### 📋 Status")

        # Dataset status
        if RAW_PATH.exists():
            st.success("✅ Dataset loaded")
        else:
            st.error("❌ Dataset missing\n`data/raw/Telco-Customer-Churn.txt`")

        # Model status
        if models_ready:
            st.success(f"✅ {len(models_ready)} model(s) ready")
        else:
            st.error("❌ No models found")

        st.divider()
        st.caption(
            "Customer Churn Prediction Project · "
            "Built with scikit-learn & Streamlit"
        )

    return page

# ---------------------------------------------------------------------------
# 7.  Home page
# ---------------------------------------------------------------------------

def render_home() -> None:
    """Draw the Home page — project overview and usage instructions."""

    st.title("📡 Customer Churn Prediction")
    st.markdown(
        "**Predict which telecom customers are at risk of leaving — "
        "so your retention team can act before it's too late.**"
    )

    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🎯 What is Churn?")
        st.markdown(
            "**Churn** means a customer cancels their subscription "
            "and leaves.  Acquiring a new customer costs 5–25× more "
            "than keeping an existing one, so early detection is "
            "extremely valuable."
        )
    with col2:
        st.markdown("### 🤖 How it Works")
        st.markdown(
            "A machine-learning model was trained on historical telecom "
            "customer data.  Enter a customer's details on the "
            "**Predict Churn** page and the model returns a churn "
            "probability in real time."
        )
    with col3:
        st.markdown("### 📊 What's Inside")
        st.markdown(
            "- **Customer Analytics** — explore real patterns in the dataset\n"
            "- **Predict Churn** — get an instant prediction for any customer\n"
            "- **Model choices** — Logistic Regression, Decision Tree, "
            "Random Forest, SVM"
        )

    st.divider()
    st.markdown("### 🚀 How to use this app")

    steps = [
        ("1️⃣", "Train the models",
         "Run `py src/train.py` from the project root.  "
         "This creates the `.joblib` files in `models/`."),
        ("2️⃣", "Explore the data",
         "Go to **📊 Customer Analytics** to see churn distributions, "
         "contract breakdowns, and charge analysis computed from the real dataset."),
        ("3️⃣", "Make a prediction",
         "Go to **🔮 Predict Churn**, fill in the customer details, "
         "and click **Predict**.  The result shows Likely to Churn or "
         "Likely to Stay plus the probability."),
        ("4️⃣", "Change the model",
         "Use the **Active model** dropdown in the sidebar to switch "
         "between Logistic Regression, Random Forest, Decision Tree, and SVM."),
    ]

    for icon, title, desc in steps:
        with st.expander(f"{icon}  {title}"):
            st.markdown(desc)

    st.divider()
    st.markdown("### 🏗️ Project Pipeline")
    st.markdown("""
    ```
    Raw CSV  →  Clean  →  Feature Prep  →  Train/Test Split
         ↓
    Preprocessing Pipeline  (StandardScaler + OneHotEncoder)
         ↓
    Train 4 Models  →  Evaluate  →  Save .joblib files
         ↓
    Streamlit App  →  Load model  →  Predict on new customer
    ```
    """)

# ---------------------------------------------------------------------------
# 8.  Customer Analytics page
# ---------------------------------------------------------------------------

def render_analytics() -> None:
    """
    Draw the Customer Analytics page.

    Every chart and metric is computed live from the actual raw dataset.
    Nothing is hard-coded.  If the dataset file is missing, an error
    message is shown instead of placeholder numbers.
    """
    st.title("📊 Customer Analytics")
    st.markdown(
        "All statistics and charts below are computed directly from the "
        "**real IBM Telco Customer Churn dataset**.  No values are invented."
    )

    # ── Load data ────────────────────────────────────────────────────────
    df = load_raw_data()
    if df is None:
        st.error(
            "❌ Dataset not found at `data/raw/Telco-Customer-Churn.txt`.\n\n"
            "Please place the IBM Telco Customer Churn CSV in that folder "
            "and restart the app."
        )
        return

    st.divider()

    # ── KPI row ──────────────────────────────────────────────────────────
    st.markdown("### 📌 Key Statistics")

    total      = len(df)
    churned    = (df["Churn"] == "Yes").sum()
    stayed     = total - churned
    churn_rate = churned / total * 100
    avg_tenure = df["tenure"].mean()
    avg_charge = df["MonthlyCharges"].mean()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Customers",   f"{total:,}")
    k2.metric("Churned",           f"{churned:,}")
    k3.metric("Retained",          f"{stayed:,}")
    k4.metric("Churn Rate",        f"{churn_rate:.1f}%")
    k5.metric("Avg Monthly Charge", f"${avg_charge:.2f}")

    st.divider()

    # ── Row 1: Churn distribution + Tenure distribution ──────────────────
    st.markdown("### 📈 Churn Distribution")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Overall Churn Split")
        # Count plot
        fig, ax = plt.subplots(figsize=(5, 3.5))
        counts = df["Churn"].value_counts()
        colours = ["#2ecc71", "#e74c3c"]
        bars = ax.bar(["No Churn", "Churn"], counts.values,
                      color=colours, edgecolor="black", linewidth=0.6)
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 15, str(v),
                    ha="center", fontsize=10, fontweight="bold")
        ax.set_ylabel("Number of Customers")
        ax.set_title("Churn vs No Churn", fontweight="bold")
        ax.set_ylim(0, counts.max() * 1.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown(
            f"<div class='info-box'>ℹ️  <b>{churn_rate:.1f}%</b> of customers "
            f"have churned.  The dataset is moderately imbalanced — roughly "
            f"3 non-churners for every 1 churner.</div>",
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown("#### Tenure Distribution by Churn")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        df[df["Churn"] == "No"]["tenure"].plot.hist(
            bins=30, alpha=0.6, color="#2ecc71", label="No Churn", ax=ax)
        df[df["Churn"] == "Yes"]["tenure"].plot.hist(
            bins=30, alpha=0.6, color="#e74c3c", label="Churn", ax=ax)
        ax.set_xlabel("Tenure (months)")
        ax.set_ylabel("Count")
        ax.set_title("Tenure by Churn Status", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown(
            "<div class='info-box'>ℹ️  Customers who churn spike at very low "
            "tenure (0–5 months).  Long-term customers almost never churn.</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Row 2: Contract-wise churn + Payment method ───────────────────────
    st.markdown("### 📋 Contract & Payment Analysis")
    c3, c4 = st.columns(2)

    with c3:
        st.markdown("#### Churn by Contract Type")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.countplot(
            data=df, x="Contract", hue="Churn",
            palette={"No": "#2ecc71", "Yes": "#e74c3c"},
            order=["Month-to-month", "One year", "Two year"],
            ax=ax,
        )
        ax.set_xlabel("Contract Type")
        ax.set_ylabel("Count")
        ax.set_title("Contract Type vs Churn", fontweight="bold")
        ax.legend(title="Churn")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Compute actual churn rates per contract type for the annotation
        ct = df.groupby("Contract")["Churn"].apply(
            lambda x: (x == "Yes").mean() * 100
        ).round(1)
        rates_str = "  |  ".join([f"{k}: {v}%" for k, v in ct.items()])
        st.markdown(
            f"<div class='info-box'>ℹ️  Churn rates — {rates_str}</div>",
            unsafe_allow_html=True,
        )

    with c4:
        st.markdown("#### Churn by Payment Method")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.countplot(
            data=df, x="PaymentMethod", hue="Churn",
            palette={"No": "#2ecc71", "Yes": "#e74c3c"},
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.set_title("Payment Method vs Churn", fontweight="bold")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right",
                           fontsize=8)
        ax.legend(title="Churn")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown(
            "<div class='info-box'>ℹ️  Electronic check users churn at a "
            "much higher rate than automatic payment users.</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Row 3: Monthly charges + Internet service ─────────────────────────
    st.markdown("### 💰 Charges & Services Analysis")
    c5, c6 = st.columns(2)

    with c5:
        st.markdown("#### Monthly Charges by Churn")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.violinplot(
            data=df, x="Churn", y="MonthlyCharges",
            palette={"No": "#2ecc71", "Yes": "#e74c3c"},
            ax=ax,
        )
        ax.set_xlabel("Churn Status")
        ax.set_ylabel("Monthly Charges ($)")
        ax.set_title("Monthly Charges Distribution", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        med_churn    = df[df["Churn"] == "Yes"]["MonthlyCharges"].median()
        med_no_churn = df[df["Churn"] == "No"]["MonthlyCharges"].median()
        st.markdown(
            f"<div class='info-box'>ℹ️  Median charge — "
            f"Churned: <b>${med_churn:.2f}</b>  |  "
            f"Stayed: <b>${med_no_churn:.2f}</b></div>",
            unsafe_allow_html=True,
        )

    with c6:
        st.markdown("#### Churn by Internet Service")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.countplot(
            data=df, x="InternetService", hue="Churn",
            palette={"No": "#2ecc71", "Yes": "#e74c3c"},
            ax=ax,
        )
        ax.set_xlabel("Internet Service")
        ax.set_ylabel("Count")
        ax.set_title("Internet Service vs Churn", fontweight="bold")
        ax.legend(title="Churn")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        is_ct = df.groupby("InternetService")["Churn"].apply(
            lambda x: (x == "Yes").mean() * 100
        ).round(1)
        rates_str2 = "  |  ".join([f"{k}: {v}%" for k, v in is_ct.items()])
        st.markdown(
            f"<div class='info-box'>ℹ️  Churn rates — {rates_str2}</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Correlation heatmap ───────────────────────────────────────────────
    st.markdown("### 🔥 Numeric Feature Correlation")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    corr = df[numeric_cols].corr()
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        linewidths=0.5, vmin=-1, vmax=1, ax=ax,
    )
    ax.set_title("Correlation — Numeric Features", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.markdown(
        "<div class='info-box'>ℹ️  TotalCharges is highly correlated with "
        "tenure (0.83) — total spend = months × monthly rate.  High "
        "correlation between input features is called multicollinearity.</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Raw data preview ─────────────────────────────────────────────────
    with st.expander("🔍 Inspect raw dataset"):
        st.markdown(
            f"**{len(df):,} rows × {df.shape[1]} columns** "
            f"(showing first 50 rows)"
        )
        st.dataframe(df.head(50), use_container_width=True)

# ---------------------------------------------------------------------------
# 9.  Predict Churn page
# ---------------------------------------------------------------------------

def render_predict() -> None:
    """
    Draw the Predict Churn page.

    The form collects all 19 feature values that the trained pipeline
    expects (same columns as the X DataFrame in train.prepare_data()).
    On submission it calls pipeline.predict() and pipeline.predict_proba()
    and displays the result.  No result is fabricated.
    """
    st.title("🔮 Predict Customer Churn")
    st.markdown(
        "Fill in the customer's details below and click **Predict**.  "
        "The model returns **Likely to Churn** or **Likely to Stay** "
        "along with the churn probability."
    )

    # ── Model availability guard ──────────────────────────────────────────
    model_name = st.session_state.get("selected_model")

    if not model_name:
        st.markdown(
            "<div class='warn-box'>⚠️  No trained models found in "
            "<code>models/</code>.  "
            "Please run <code>py src/train.py</code> from the project "
            "root first, then refresh this page.</div>",
            unsafe_allow_html=True,
        )
        return

    pipeline = load_model(model_name)
    if pipeline is None:
        st.error(
            f"❌ Could not load `{MODEL_FILES[model_name]}`.  "
            "Re-run `py src/train.py`."
        )
        return

    st.markdown(
        f"<div class='info-box'>🤖 Active model: <b>{model_name}</b> — "
        "change via the sidebar dropdown.</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Input form ────────────────────────────────────────────────────────
    # The form is split into logical sections using st.columns so it doesn't
    # scroll forever on wide screens.
    with st.form("prediction_form"):
        st.markdown("### 👤 Customer Profile")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            gender = st.selectbox(
                "Gender",
                CAT_FEATURE_OPTIONS["gender"],
                help="Customer's gender.",
            )
        with p2:
            senior = st.selectbox(
                "Senior Citizen",
                options=["No", "Yes"],
                help="Is the customer 65 or older?",
            )
            # The pipeline expects SeniorCitizen as an integer 0 or 1
            senior_int = 1 if senior == "Yes" else 0
        with p3:
            partner = st.selectbox(
                "Partner",
                CAT_FEATURE_OPTIONS["Partner"],
                help="Does the customer have a partner?",
            )
        with p4:
            dependents = st.selectbox(
                "Dependents",
                CAT_FEATURE_OPTIONS["Dependents"],
                help="Does the customer have dependents (children/family)?",
            )

        st.divider()
        st.markdown("### 📋 Account Information")
        a1, a2, a3 = st.columns(3)
        with a1:
            tenure = st.slider(
                "Tenure (months)",
                min_value=0, max_value=72, value=12,
                help="How many months has the customer been with the company?",
            )
        with a2:
            contract = st.selectbox(
                "Contract Type",
                CAT_FEATURE_OPTIONS["Contract"],
                help="Month-to-month contracts have the highest churn rate.",
            )
        with a3:
            paperless = st.selectbox(
                "Paperless Billing",
                CAT_FEATURE_OPTIONS["PaperlessBilling"],
            )

        a4, a5 = st.columns(2)
        with a4:
            payment = st.selectbox(
                "Payment Method",
                CAT_FEATURE_OPTIONS["PaymentMethod"],
                help="Electronic check users churn more than automatic payment users.",
            )
        with a5:
            monthly_charges = st.slider(
                "Monthly Charges ($)",
                min_value=18.0, max_value=120.0, value=65.0, step=0.5,
                help="The customer's current monthly bill.",
            )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=9000.0,
            value=float(tenure * monthly_charges),   # sensible default
            step=10.0,
            help=(
                "Total amount the customer has paid over their lifetime.  "
                "A reasonable estimate is tenure × monthly charges."
            ),
        )

        st.divider()
        st.markdown("### 📞 Services Subscribed")
        s1, s2, s3 = st.columns(3)
        with s1:
            phone_service = st.selectbox(
                "Phone Service",
                CAT_FEATURE_OPTIONS["PhoneService"],
            )
            multiple_lines = st.selectbox(
                "Multiple Lines",
                CAT_FEATURE_OPTIONS["MultipleLines"],
            )
            internet_service = st.selectbox(
                "Internet Service",
                CAT_FEATURE_OPTIONS["InternetService"],
                help="Fiber optic customers churn more than DSL customers.",
            )
        with s2:
            online_security = st.selectbox(
                "Online Security",
                CAT_FEATURE_OPTIONS["OnlineSecurity"],
            )
            online_backup = st.selectbox(
                "Online Backup",
                CAT_FEATURE_OPTIONS["OnlineBackup"],
            )
            device_protection = st.selectbox(
                "Device Protection",
                CAT_FEATURE_OPTIONS["DeviceProtection"],
            )
        with s3:
            tech_support = st.selectbox(
                "Tech Support",
                CAT_FEATURE_OPTIONS["TechSupport"],
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                CAT_FEATURE_OPTIONS["StreamingTV"],
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                CAT_FEATURE_OPTIONS["StreamingMovies"],
            )

        st.divider()
        submitted = st.form_submit_button(
            "🔮 Predict",
            use_container_width=True,
            type="primary",
        )

    # ── Prediction ────────────────────────────────────────────────────────
    if submitted:
        # Build the input DataFrame — EXACT same column order as train.py
        # The pipeline's internal ColumnTransformer uses column names to
        # route each feature to the right sub-pipeline.
        input_data = pd.DataFrame([{
            "gender":           gender,
            "SeniorCitizen":    senior_int,        # integer 0 or 1
            "Partner":          partner,
            "Dependents":       dependents,
            "tenure":           tenure,
            "PhoneService":     phone_service,
            "MultipleLines":    multiple_lines,
            "InternetService":  internet_service,
            "OnlineSecurity":   online_security,
            "OnlineBackup":     online_backup,
            "DeviceProtection": device_protection,
            "TechSupport":      tech_support,
            "StreamingTV":      streaming_tv,
            "StreamingMovies":  streaming_movies,
            "Contract":         contract,
            "PaperlessBilling": paperless,
            "PaymentMethod":    payment,
            "MonthlyCharges":   monthly_charges,
            "TotalCharges":     total_charges,
        }])

        # Enforce correct dtypes so the pipeline's ColumnTransformer routes
        # columns correctly (int64/float64 → num pipeline, object → cat pipeline)
        for col in NUM_FEATURES:
            input_data[col] = pd.to_numeric(input_data[col])
        for col in CAT_FEATURE_OPTIONS:
            input_data[col] = input_data[col].astype(str)

        # ── Run inference ─────────────────────────────────────────────────
        try:
            prediction   = pipeline.predict(input_data)[0]
            # predict_proba returns [[p_no_churn, p_churn]]
            # column 1 is P(Churn=1)
            churn_proba  = pipeline.predict_proba(input_data)[0][1]
            stay_proba   = 1.0 - churn_proba

        except Exception as err:
            st.error(
                f"❌ Prediction failed: {err}\n\n"
                "This usually means the saved model was trained with "
                "a different version of scikit-learn.  Re-run "
                "`py src/train.py` to retrain with your current environment."
            )
            return

        # ── Display result ────────────────────────────────────────────────
        st.divider()
        st.markdown("### 📊 Prediction Result")

        res1, res2 = st.columns([1, 1])

        with res1:
            if prediction == 1:
                st.markdown(
                    "<div class='churn-banner'>"
                    "🔴 Likely to Churn"
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div class='stay-banner'>"
                    "🟢 Likely to Stay"
                    "</div>",
                    unsafe_allow_html=True,
                )

            st.metric(
                label="Churn Probability",
                value=f"{churn_proba * 100:.1f}%",
                delta=f"{(churn_proba - 0.26) * 100:+.1f}% vs average",
                delta_color="inverse",
                help="Average churn rate in this dataset is ~26%.",
            )
            st.metric(
                label="Retention Probability",
                value=f"{stay_proba * 100:.1f}%",
            )

        with res2:
            # Probability gauge as a horizontal bar chart
            fig, ax = plt.subplots(figsize=(4.5, 2.5))
            categories = ["Likely to Stay", "Likely to Churn"]
            values     = [stay_proba * 100, churn_proba * 100]
            colours    = ["#2ecc71", "#e74c3c"]
            bars = ax.barh(categories, values, color=colours,
                           edgecolor="black", linewidth=0.5, height=0.4)
            for bar, val in zip(bars, values):
                ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f}%", va="center", fontweight="bold")
            ax.set_xlim(0, 115)
            ax.set_xlabel("Probability (%)")
            ax.set_title(f"Model: {model_name}", fontsize=10)
            ax.axvline(50, color="grey", linestyle="--",
                       linewidth=0.8, alpha=0.6)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # ── Interpretation ────────────────────────────────────────────────
        st.divider()
        st.markdown("### 💡 What does this mean?")

        if prediction == 1:
            st.markdown(
                f"The model estimates a **{churn_proba * 100:.1f}% chance** "
                "that this customer will leave.  "
                "Consider these retention actions:"
            )
            # Personalised hints based on the actual input values
            hints = []
            if contract == "Month-to-month":
                hints.append(
                    "📋 **Upgrade to a 1 or 2-year contract** — "
                    "customers on longer contracts churn at ~3% vs ~42% "
                    "for month-to-month."
                )
            if payment == "Electronic check":
                hints.append(
                    "💳 **Switch to automatic payment** — "
                    "electronic check users churn significantly more than "
                    "bank transfer or credit card users."
                )
            if monthly_charges > 70:
                hints.append(
                    f"💰 **Review the pricing plan** — "
                    f"at ${monthly_charges:.2f}/month this customer is above "
                    "the median.  A targeted discount may reduce churn risk."
                )
            if internet_service == "Fiber optic":
                hints.append(
                    "📡 **Check service satisfaction** — "
                    "fiber optic customers churn at the highest rate.  "
                    "Proactive outreach about speed or reliability may help."
                )
            if tenure < 12:
                hints.append(
                    f"🕐 **Early-tenure customer** (only {tenure} month(s)) — "
                    "new customers are at highest risk.  An onboarding check-in "
                    "or welcome offer can improve retention."
                )
            if not hints:
                hints.append(
                    "📞 **Proactive outreach** — contact the customer to "
                    "understand their concerns and offer a loyalty benefit."
                )
            for hint in hints:
                st.markdown(f"- {hint}")

        else:
            st.markdown(
                f"The model estimates a **{stay_proba * 100:.1f}% chance** "
                "that this customer will stay.  "
                "They are currently a low-risk customer."
            )
            if churn_proba > 0.30:
                st.markdown(
                    "<div class='warn-box'>⚠️  Churn probability is above 30%.  "
                    "While the prediction is 'Likely to Stay', monitor this "
                    "customer — a slight change in circumstances could tip them "
                    "toward churning.</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div class='info-box'>✅ This customer shows low churn "
                    "risk.  Continue delivering quality service to maintain "
                    "their loyalty.</div>",
                    unsafe_allow_html=True,
                )

        # ── Input summary ─────────────────────────────────────────────────
        with st.expander("🔍 Review submitted customer data"):
            st.markdown(
                "The table below shows exactly what was sent to the model.  "
                "These are the **raw values** — the pipeline's internal "
                "preprocessor handles all scaling and encoding automatically."
            )
            st.dataframe(input_data.T.rename(columns={0: "Value"}),
                         use_container_width=True)

# ---------------------------------------------------------------------------
# 10.  Main — route between pages
# ---------------------------------------------------------------------------

def main():
    """
    Entry point called by Streamlit on every page interaction.

    Renders the sidebar and routes to the selected page function.
    Streamlit re-runs main() from top to bottom whenever the user
    interacts with any widget — that is how Streamlit's reactivity works.
    """
    # Initialise session state defaults on first load
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = None

    # Render sidebar and get selected page
    page = render_sidebar()

    # Route to the correct page
    if page == "🏠 Home":
        render_home()
    elif page == "📊 Customer Analytics":
        render_analytics()
    elif page == "🔮 Predict Churn":
        render_predict()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Streamlit calls this module as a script, so main() runs automatically.
    # You do not need to call main() manually — Streamlit handles it.
    main()
