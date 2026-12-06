# _fix_app_v2.py  --  run from project root:  py _fix_app_v2.py
import pathlib, re, ast

p = pathlib.Path(r'c:\Users\ASUS\OneDrive\Desktop\Customer-Churn-Prediction\app\streamlit_app.py')
txt = p.read_text(encoding='utf-8')

# ── FIX 1: replace the entire broken top section (up to the stable marker) ─
MARKER = '# ---------------------------------------------------------------------------\n# 2.  Paths'
idx = txt.find(MARKER)
assert idx != -1, 'Marker not found'
lower = txt[idx:]  # keep everything from section 2 downward unchanged

new_top = """\
\"\"\"
streamlit_app.py
================
Professional Streamlit web application for the Customer Churn Prediction project.

Pages
-----
  Home               -- project overview and how-to-use guide
  Customer Analytics  -- charts from the actual raw dataset
  Predict Churn       -- customer input form -> live model prediction

Run from the project root:
    streamlit run app/streamlit_app.py
\"\"\"

# ---------------------------------------------------------------------------
# 0.  Imports
# ---------------------------------------------------------------------------
import os
import time
import warnings
import pathlib

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')           # non-interactive backend -- Streamlit renders figures
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# 1.  Page configuration  (MUST be the very first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title='Customer Churn Predictor',
    page_icon='\U0001f4e1',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ---------------------------------------------------------------------------
# 1b.  Auto-train  (cached -- runs at most ONCE per server process)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _ensure_models_trained():
    \"\"\"
    Train all four model pipelines when their .joblib files are missing.

    @st.cache_resource guarantees this function body executes at most ONCE
    per Streamlit server process regardless of how many times the script
    reruns due to widget interactions.  On every subsequent rerun the
    cached True is returned instantly -- no retraining.

    Returns True when models are ready (already existed or just trained).
    \"\"\"
    from sklearn.preprocessing   import StandardScaler, OneHotEncoder, LabelEncoder
    from sklearn.impute           import SimpleImputer
    from sklearn.compose          import ColumnTransformer
    from sklearn.pipeline         import Pipeline
    from sklearn.base             import clone          # sklearn.base, not sklearn.utils
    from sklearn.calibration      import CalibratedClassifierCV
    from sklearn.linear_model     import LogisticRegression
    from sklearn.tree             import DecisionTreeClassifier
    from sklearn.ensemble         import RandomForestClassifier
    from sklearn.svm              import SVC
    from sklearn.model_selection  import train_test_split

    # Absolute paths derived from this file -- works from any cwd
    _ROOT = pathlib.Path(__file__).resolve().parent.parent
    _RAW  = _ROOT / 'data' / 'raw' / 'Telco-Customer-Churn.txt'
    _MDIR = _ROOT / 'models'
    _MDIR.mkdir(exist_ok=True)

    needed = ['logistic_regression.joblib', 'decision_tree.joblib',
              'random_forest.joblib', 'svm.joblib']

    if all((_MDIR / f).exists() for f in needed):
        return True        # already trained -- nothing to do

    if not _RAW.exists():
        return False       # dataset missing -- handled gracefully elsewhere

    banner = st.empty()
    banner.info('\u23f3 First-time setup: training models on the dataset. '
                'This takes about 3 minutes and only happens once...')

    # Data preparation (mirrors src/train.prepare_data)
    df = pd.read_csv(_RAW)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges'])   # no inplace -- avoids pandas 2.x warning
    df = df.drop(columns=['customerID'])
    from sklearn.preprocessing import LabelEncoder as _LE
    le = _LE()
    df['Churn'] = le.fit_transform(df['Churn'])
    X = df.drop(columns=['Churn'])
    y = df['Churn']

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    # Column detection: 'object' only -- 'str' is not a valid pandas dtype alias
    num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()

    num_pipe = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('sc',  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ('imp', SimpleImputer(strategy='most_frequent')),
        ('enc', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipe, num_cols),
        ('cat', cat_pipe, cat_cols),
    ])

    # SVC(probability=True) is deprecated in scikit-learn 1.9+ -- use Calibrated wrapper
    svc_base      = SVC(kernel='rbf', random_state=42, class_weight='balanced')
    svc_calibrated = CalibratedClassifierCV(svc_base, ensemble=False)

    model_defs = {
        'logistic_regression': LogisticRegression(
            max_iter=1000, random_state=42, class_weight='balanced'),
        'decision_tree': DecisionTreeClassifier(
            max_depth=5, random_state=42, class_weight='balanced'),
        'random_forest': RandomForestClassifier(
            n_estimators=100, random_state=42,
            class_weight='balanced', n_jobs=-1),
        'svm': svc_calibrated,
    }

    for key, clf in model_defs.items():
        banner.info(f'\u23f3 Training {key.replace("_", " ").title()}...')
        pipe = Pipeline([
            ('preprocessor', clone(preprocessor)),
            ('classifier',   clf),
        ])
        pipe.fit(X_train, y_train)
        joblib.dump(pipe, _MDIR / f'{key}.joblib')

    (_MDIR / 'best_model.txt').write_text('Logistic Regression')
    banner.success('\u2705 Models trained and ready!')
    time.sleep(2)
    banner.empty()
    return True


# Trigger once per server process -- cache_resource prevents re-execution on reruns
_ensure_models_trained()

"""

new_top = new_top.lstrip('\n')

# ── FIX 2: also fix pd.DataFrame | None union hint in the lower section ─────
lower = lower.replace(
    'def load_raw_data() -> pd.DataFrame | None:',
    'def load_raw_data():  # returns pd.DataFrame or None'
)

# ── FIX 3: inplace=True deprecation in load_raw_data ─────────────────────────
lower = lower.replace(
    'df.dropna(subset=["TotalCharges"], inplace=True)',
    'df = df.dropna(subset=["TotalCharges"])'
)

final = new_top + lower
p.write_text(final, encoding='utf-8')
print(f'Written {len(final)} chars')

try:
    ast.parse(final)
    print('Syntax: OK')
except SyntaxError as e:
    print(f'Syntax ERROR: {e}')
    exit(1)
