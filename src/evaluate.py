"""
evaluate.py
===========
Loads every trained model pipeline from models/, reconstructs the
identical test set that train.py used, and produces a complete
evaluation report:

  1. Classification report   — per-class Precision, Recall, F1
  2. Confusion matrix        — heatmap per model  → reports/figures/
  3. ROC curve               — all models on one chart → reports/figures/
  4. Model comparison table  — printed + saved as CSV
  5. Performance bar chart   — Accuracy, F1, ROC-AUC side-by-side
  6. Best-model discussion   — why Recall matters for churn, and why
                               accuracy alone is a bad selection criterion

⚠️  No results are invented.
     Every number on screen is computed live from pipeline.predict()
     and pipeline.predict_proba() on the held-out test set.

Run from the project root:
    py src/evaluate.py
"""

# ---------------------------------------------------------------------------
# 0.  Imports
# ---------------------------------------------------------------------------
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import joblib

from sklearn.preprocessing   import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1.  Paths
# ---------------------------------------------------------------------------
RAW_PATH   = os.path.join("data", "raw",        "Telco-Customer-Churn.txt")
MODEL_DIR  = "models"
FIG_DIR    = os.path.join("reports", "figures")
REPORT_DIR = "reports"

os.makedirs(FIG_DIR,    exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Map human-readable names → .joblib filenames
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree":       "decision_tree.joblib",
    "Random Forest":       "random_forest.joblib",
    "SVM":                 "svm.joblib",
}

# Colour palette — one colour per model, used consistently across all charts
MODEL_COLOURS = {
    "Logistic Regression": "#3498db",   # blue
    "Decision Tree":       "#e67e22",   # orange
    "Random Forest":       "#2ecc71",   # green
    "SVM":                 "#9b59b6",   # purple
}


# ---------------------------------------------------------------------------
# 2.  Reconstruct the identical test set that train.py used
# ---------------------------------------------------------------------------
def load_test_set(raw_path: str = RAW_PATH):
    """
    Re-run the exact same data-preparation and split steps as train.py
    so we get the identical X_test / y_test that the models were NOT
    trained on.

    Why reproduce the split here instead of loading X_test.csv?
    ------------------------------------------------------------
    The saved model pipelines (from train.py) each contain their own
    fitted preprocessor that expects RAW input — the same 19-column
    DataFrame that comes straight out of cleaning, before any encoding
    or scaling.

    If we passed the already-processed X_test.csv from preprocessing.py
    into these pipelines, the preprocessor inside the pipeline would run
    a second time on already-encoded data, producing garbage.

    Solution: re-create the raw test split (same seed = same rows),
    then let each pipeline's internal preprocessor handle the rest.

    Parameters
    ----------
    raw_path : str  — path to the raw CSV

    Returns
    -------
    X_test : pd.DataFrame  — raw (unprocessed) test features
    y_test : pd.Series     — integer labels  (0 = No Churn, 1 = Churn)
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"\n❌  Raw data file not found: {raw_path}\n"
            "    → Place Telco-Customer-Churn.txt in data/raw/"
        )

    df = pd.read_csv(raw_path)

    # --- Exactly the same cleaning steps as train.prepare_data() ---
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(subset=["TotalCharges"], inplace=True)
    df.drop(columns=["customerID"], inplace=True)

    le = LabelEncoder()
    df["Churn"] = le.fit_transform(df["Churn"])   # No→0, Yes→1

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # --- Exactly the same split as train.split() ---
    # Same test_size, random_state, and stratify → same rows in X_test
    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"✅  Test set reconstructed  →  {X_test.shape[0]:,} rows × "
          f"{X_test.shape[1]} columns")
    print(f"    Churn rate in test set: "
          f"{y_test.mean() * 100:.1f}%  (should match training ~26 %)")
    return X_test, y_test


# ---------------------------------------------------------------------------
# 3.  Load trained model pipelines
# ---------------------------------------------------------------------------
def load_models(model_dir: str = MODEL_DIR) -> dict:
    """
    Load every .joblib pipeline that exists in model_dir.

    Each file is a complete scikit-learn Pipeline containing:
      • A fitted ColumnTransformer  (preprocessor — already trained on X_train)
      • A trained classifier

    If a file is missing we skip it and warn the user rather than crashing,
    so evaluating three models still works even if one failed to train.

    Parameters
    ----------
    model_dir : str  — folder containing the .joblib files

    Returns
    -------
    dict  —  { 'Model Name': fitted Pipeline }
    """
    pipelines = {}
    missing   = []

    for name, filename in MODEL_FILES.items():
        filepath = os.path.join(model_dir, filename)
        if os.path.exists(filepath):
            pipelines[name] = joblib.load(filepath)
            size_kb = os.path.getsize(filepath) / 1024
            print(f"  ✅  Loaded  {filename}  ({size_kb:.0f} KB)")
        else:
            missing.append(filename)
            print(f"  ⚠️   Missing {filename}  — skipping")

    if not pipelines:
        raise RuntimeError(
            "\n❌  No trained model files found in models/.\n"
            "    → Run  py src/train.py  first."
        )
    if missing:
        print(f"\n  ℹ️   {len(missing)} model(s) skipped. "
              "Run py src/train.py to train all models.")
    return pipelines


# ---------------------------------------------------------------------------
# 4.  Compute all evaluation metrics for every model
# ---------------------------------------------------------------------------
def compute_metrics(
    pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Run each pipeline on the test set and compute five metrics.

    Metrics explained
    -----------------
    Accuracy
        (True Positives + True Negatives) / Total predictions.
        How often is the model right overall?
        ⚠️  MISLEADING for imbalanced data.
        A model that always predicts 'No Churn' would score ~74 %
        accuracy on this dataset — but it catches zero churners.
        Never use accuracy as the sole selection criterion here.

    Precision  (for the Churn class)
        True Positives / (True Positives + False Positives)
        = of all customers we FLAG as churners, how many actually churned?
        Low precision → too many false alarms → wasted retention offers.

    Recall  (for the Churn class)  ← most important for churn prediction
        True Positives / (True Positives + False Negatives)
        = of all customers who actually churned, how many did we CATCH?

        Why Recall matters most for churn:
        Every missed churner (False Negative) is a customer who leaves
        without the company getting a chance to intervene.  Acquiring a
        new customer costs 5-25× more than retaining an existing one.
        A model with high Recall misses fewer churners, even if it also
        flags some customers who would have stayed (lower Precision).
        The business cost of a missed churner far outweighs the cost of
        an unnecessary retention call.

    F1-score
        2 × (Precision × Recall) / (Precision + Recall)
        The harmonic mean — penalises models that are extreme in either
        direction.  A good single metric when both Precision and Recall
        matter but the dataset is imbalanced.

    ROC-AUC
        Area Under the Receiver Operating Characteristic Curve.
        Measures the model's ability to RANK churners above non-churners
        across every possible decision threshold.
        0.5 = random guessing,  1.0 = perfect separation.
        Threshold-independent and robust to class imbalance — the best
        single metric for comparing classifiers on imbalanced binary data.

    Precision-Recall trade-off
    --------------------------
    Precision and Recall move in opposite directions as you change the
    decision threshold (the probability cut-off for predicting 'Churn'):
      • Lower threshold → flag more customers as churners
        → Recall goes up (catch more real churners)
        → Precision goes down (more false alarms)
      • Higher threshold → only flag very confident churners
        → Precision goes up (fewer false alarms)
        → Recall goes down (miss more real churners)
    For a churn use case, most businesses prefer higher Recall at the
    cost of some Precision — it is cheaper to call a loyal customer once
    than to lose a churner forever.

    Parameters
    ----------
    pipelines : dict           — { name: fitted Pipeline }
    X_test    : pd.DataFrame   — raw test features (pipeline preprocesses internally)
    y_test    : pd.Series      — ground-truth labels

    Returns
    -------
    pd.DataFrame  — one row per model, columns = metric names
    """
    rows = []

    for name, pipeline in pipelines.items():
        # predict() returns class labels  (0 or 1)
        y_pred = pipeline.predict(X_test)

        # predict_proba() returns [[p_no_churn, p_churn], ...]
        # column index 1 = probability of Churn
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        rows.append({
            "Model":     name,
            "Accuracy":  round(accuracy_score (y_test, y_pred),                4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":    round(recall_score   (y_test, y_pred, zero_division=0), 4),
            "F1-score":  round(f1_score       (y_test, y_pred, zero_division=0), 4),
            "ROC-AUC":   round(roc_auc_score  (y_test, y_proba),                4),
        })

    df = (pd.DataFrame(rows)
            .sort_values("ROC-AUC", ascending=False)
            .reset_index(drop=True))
    return df


# ---------------------------------------------------------------------------
# 5.  Print classification reports
# ---------------------------------------------------------------------------
def print_classification_reports(
    pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """
    Print a full per-class classification report for every model.

    A classification report shows Precision, Recall, and F1-score
    separately for EACH class (No Churn and Churn) plus a weighted
    average.  This gives much more detail than a single accuracy number.

    Reading the report
    ------------------
    Look at the 'Churn' row (class 1):
      • High Recall here means the model catches most churners.
      • High Precision here means when it flags a churner, it's right.
    Look at 'macro avg':
      • The unweighted average across both classes — treats both classes
        as equally important regardless of how many samples each has.
    Look at 'weighted avg':
      • Weighted by the number of samples per class — dominated by the
        majority class (No Churn), so less informative for us.

    Parameters
    ----------
    pipelines : dict
    X_test    : pd.DataFrame
    y_test    : pd.Series
    """
    for name, pipeline in pipelines.items():
        y_pred = pipeline.predict(X_test)
        print(f"\n{'═' * 55}")
        print(f"  Classification Report — {name}")
        print(f"{'═' * 55}")
        print(classification_report(
            y_test, y_pred,
            target_names=["No Churn (0)", "Churn (1)"],
            zero_division=0,
        ))
        # Confusion matrix values in plain text for easy reading
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        print(f"  Confusion matrix breakdown:")
        print(f"    True  Negatives  (correctly predicted No Churn) : {tn}")
        print(f"    False Positives  (said Churn, was No Churn)     : {fp}")
        print(f"    False Negatives  (said No Churn, was Churn) ⚠️  : {fn}")
        print(f"    True  Positives  (correctly predicted Churn)    : {tp}")
        print(f"\n  ⚠️   False Negatives = churners the model MISSED.")
        print(f"       A lower FN count means higher Recall.")


# ---------------------------------------------------------------------------
# 6.  Plot and save confusion matrix heatmaps
# ---------------------------------------------------------------------------
def plot_confusion_matrices(
    pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fig_dir: str = FIG_DIR,
) -> None:
    """
    Draw a heatmap of the confusion matrix for each model and save it.

    What is a confusion matrix?
    ---------------------------
    A 2×2 table that counts four outcomes for every prediction:

                        Predicted No Churn  |  Predicted Churn
    Actual No Churn  →  True Negative (TN)  |  False Positive (FP)
    Actual Churn     →  False Negative (FN) |  True Positive (TP)

    Reading the heatmap
    -------------------
    • Dark squares on the main diagonal (top-left, bottom-right) = good.
      Those are correct predictions.
    • The bottom-left cell (FN) = churners the model missed.
      For churn prediction, we want this number as LOW as possible.
    • The top-right cell (FP) = loyal customers wrongly flagged.
      These get unnecessary retention calls — costly but not catastrophic.

    Files saved
    -----------
    reports/figures/confusion_matrix_logistic_regression.png
    reports/figures/confusion_matrix_decision_tree.png
    reports/figures/confusion_matrix_random_forest.png
    reports/figures/confusion_matrix_svm.png

    Parameters
    ----------
    pipelines : dict
    X_test    : pd.DataFrame
    y_test    : pd.Series
    fig_dir   : str
    """
    labels = ["No Churn", "Churn"]

    for name, pipeline in pipelines.items():
        y_pred = pipeline.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots(figsize=(5, 4))

        sns.heatmap(
            cm,
            annot=True,          # show numbers in each cell
            fmt="d",             # integer format (not scientific notation)
            cmap="Blues",        # darker = more predictions in that cell
            xticklabels=labels,
            yticklabels=labels,
            linewidths=0.5,
            ax=ax,
        )

        ax.set_title(f"Confusion Matrix — {name}", fontsize=12,
                     fontweight="bold", pad=10)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("Actual Label",    fontsize=10)

        # Annotate the False Negative cell with a warning marker
        # FN is at row=1 (Actual Churn), col=0 (Predicted No Churn)
        fn = cm[1, 0]
        ax.text(
            0.5, 1.5,
            f"⚠️ Missed\nchurners\n= {fn}",
            ha="center", va="center",
            fontsize=8, color="red", fontweight="bold",
        )

        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        filepath  = os.path.join(fig_dir, f"confusion_matrix_{safe_name}.png")
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  💾  Saved → {filepath}")


# ---------------------------------------------------------------------------
# 7.  Plot and save ROC curves (all models on one chart)
# ---------------------------------------------------------------------------
def plot_roc_curves(
    pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fig_dir: str = FIG_DIR,
) -> None:
    """
    Draw all models' ROC curves on a single chart for direct comparison.

    What is a ROC curve?
    --------------------
    ROC stands for Receiver Operating Characteristic.
    The curve plots True Positive Rate (Recall) on the y-axis against
    False Positive Rate on the x-axis as the decision threshold changes
    from 0 to 1.

      True Positive Rate  = TP / (TP + FN)  = Recall
        → fraction of real churners we catch
      False Positive Rate = FP / (FP + TN)
        → fraction of non-churners we wrongly flag

    A perfect model's curve reaches the top-left corner (TPR=1, FPR=0).
    The diagonal dashed line = a random classifier (AUC = 0.50).
    A model further from the diagonal (higher AUC) is better.

    Why ROC-AUC beats Accuracy for model selection
    -----------------------------------------------
    Accuracy counts one threshold (usually 0.5).  ROC-AUC summarises
    performance at ALL thresholds — it tells you how well the model
    separates churners from non-churners regardless of where you set
    the cut-off.  On imbalanced data like this (~26 % churn), a high
    accuracy can hide a terrible Recall.  ROC-AUC cannot be gamed by
    simply predicting the majority class.

    File saved
    ----------
    reports/figures/roc_curves_all_models.png

    Parameters
    ----------
    pipelines : dict
    X_test    : pd.DataFrame
    y_test    : pd.Series
    fig_dir   : str
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, pipeline in pipelines.items():
        y_proba          = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _      = roc_curve(y_test, y_proba)
        roc_auc_val      = auc(fpr, tpr)
        colour           = MODEL_COLOURS.get(name, None)

        ax.plot(
            fpr, tpr,
            label=f"{name}  (AUC = {roc_auc_val:.4f})",
            color=colour,
            linewidth=2.0,
        )

    # Diagonal = random classifier baseline
    ax.plot(
        [0, 1], [0, 1],
        linestyle="--", color="grey", linewidth=1.2,
        label="Random classifier  (AUC = 0.50)",
    )

    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate  (1 − Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate  (Recall)", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(fig_dir, "roc_curves_all_models.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  💾  Saved → {filepath}")


# ---------------------------------------------------------------------------
# 8.  Print and save model comparison table
# ---------------------------------------------------------------------------
def print_comparison_table(
    metrics_df: pd.DataFrame,
    report_dir: str = REPORT_DIR,
) -> None:
    """
    Print the comparison table to the console and save it as a CSV.

    The table is sorted by ROC-AUC (descending) — not by Accuracy.

    Why not sort by Accuracy?
    -------------------------
    On this dataset a model could achieve ~74 % accuracy by always
    predicting 'No Churn' — matching the majority class.  That model
    would have 0 % Recall (it catches zero churners) and would be
    completely useless.  Sorting by ROC-AUC ensures we rank models by
    their real discriminative ability.

    The right selection criterion depends on the business priority:
      • Maximise Recall    → catch the most churners (may annoy some loyal customers)
      • Maximise Precision → only contact very likely churners (misses some)
      • Maximise F1        → balance between the two
      • Maximise ROC-AUC   → best overall discriminator at any threshold

    For most churn use cases: prioritise Recall and F1, use ROC-AUC
    to compare overall model quality.

    File saved
    ----------
    reports/model_comparison.csv

    Parameters
    ----------
    metrics_df  : pd.DataFrame
    report_dir  : str
    """
    print(f"\n{'═' * 70}")
    print("  Model Comparison Table  (sorted by ROC-AUC, highest first)")
    print(f"{'═' * 70}")
    print(metrics_df.to_string(index=False))
    print(f"\n  ⚠️   Do NOT select the best model based on Accuracy alone.")
    print(f"       On this imbalanced dataset, always check Recall and ROC-AUC.")

    # Save to CSV so it can be pasted into reports
    csv_path = os.path.join(report_dir, "model_comparison.csv")
    metrics_df.to_csv(csv_path, index=False)
    print(f"\n  💾  Comparison table saved → {csv_path}")


# ---------------------------------------------------------------------------
# 9.  Plot and save performance bar chart
# ---------------------------------------------------------------------------
def plot_performance_bar_chart(
    metrics_df: pd.DataFrame,
    fig_dir: str = FIG_DIR,
) -> None:
    """
    Draw a grouped bar chart comparing Accuracy, F1-score, and ROC-AUC
    for all models side by side.

    Why these three metrics?
    ------------------------
    • Accuracy   — included for reference, but highlighted as potentially
                   misleading on imbalanced data.
    • F1-score   — balances Precision and Recall; better than Accuracy.
    • ROC-AUC    — best single metric for overall model quality on
                   imbalanced binary classification.

    Recall is shown as a separate annotation so it stands out as the
    critical business metric for churn retention.

    File saved
    ----------
    reports/figures/model_performance_comparison.png

    Parameters
    ----------
    metrics_df : pd.DataFrame  — from compute_metrics()
    fig_dir    : str
    """
    models   = metrics_df["Model"].tolist()
    n_models = len(models)

    # Metrics to plot as grouped bars
    bar_metrics = ["Accuracy", "F1-score", "ROC-AUC"]
    bar_colours = ["#95a5a6", "#3498db", "#e74c3c"]
    # grey for Accuracy (de-emphasised), blue for F1, red for ROC-AUC

    x       = np.arange(n_models)
    width   = 0.22                    # width of each bar
    offsets = [-width, 0, width]      # position each metric group

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (metric, colour) in enumerate(zip(bar_metrics, bar_colours)):
        values = metrics_df[metric].tolist()
        bars   = ax.bar(
            x + offsets[i],
            values,
            width,
            label=metric,
            color=colour,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        # Label each bar with its value
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom",
                fontsize=7.5, fontweight="bold",
            )

    # Overlay Recall as individual markers so it is clearly visible
    recall_vals = metrics_df["Recall"].tolist()
    ax.scatter(
        x, recall_vals,
        color="#f39c12", zorder=5, s=80,
        label="Recall ⭐ (business priority)",
        marker="D",   # diamond marker
    )
    for xi, rv in zip(x, recall_vals):
        ax.text(xi, rv + 0.015, f"{rv:.3f}",
                ha="center", fontsize=7.5, color="#f39c12", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        "Model Performance Comparison\n"
        "(⭐ Recall = fraction of real churners caught — most critical for business)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Add a footnote about accuracy
    fig.text(
        0.5, -0.02,
        "⚠️  Accuracy can be misleading on imbalanced data (~26 % churn). "
        "Use F1-score and ROC-AUC for model selection.",
        ha="center", fontsize=8.5, style="italic", color="#c0392b",
    )

    plt.tight_layout()
    filepath = os.path.join(fig_dir, "model_performance_comparison.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  💾  Saved → {filepath}")


# ---------------------------------------------------------------------------
# 10.  Precision-Recall trade-off explanation + best model discussion
# ---------------------------------------------------------------------------
def print_evaluation_summary(metrics_df: pd.DataFrame) -> None:
    """
    Print a plain-English summary of:
      • Why Recall is the most important metric for churn
      • The Precision-Recall trade-off
      • Which model to choose and why
      • Why accuracy alone is insufficient

    No numbers here are made up — every statement refers to the actual
    metrics_df values computed from pipeline.predict() above.

    Parameters
    ----------
    metrics_df : pd.DataFrame  — from compute_metrics()
    """
    best_roc  = metrics_df.iloc[0]           # top row = highest ROC-AUC
    best_rec  = metrics_df.loc[metrics_df["Recall"].idxmax()]
    best_f1   = metrics_df.loc[metrics_df["F1-score"].idxmax()]
    best_acc  = metrics_df.loc[metrics_df["Accuracy"].idxmax()]

    print(f"\n{'═' * 70}")
    print("  Evaluation Summary & Model Selection Guide")
    print(f"{'═' * 70}")

    print("""
  ── Why Recall matters most for churn prediction ──────────────────────
  Every customer who actually churns but is NOT flagged by the model is
  called a False Negative.  For the business this means:
    • The customer leaves without any intervention.
    • Acquiring a replacement costs 5–25× more than keeping them.
    • The revenue loss is permanent.

  Recall = True Positives / (True Positives + False Negatives)
         = "of all customers who really churned, what fraction did we catch?"

  A higher Recall means fewer missed churners — directly translating to
  saved revenue and lower customer acquisition costs.

  ── Precision-Recall trade-off ────────────────────────────────────────
  Precision and Recall compete with each other:

    If we LOWER the decision threshold (e.g., predict Churn when
    P(churn) > 0.3 instead of > 0.5):
      ✅ Recall goes UP   — we catch more real churners
      ⚠️  Precision goes DOWN — we also flag more loyal customers
         → more unnecessary retention calls, higher cost

    If we RAISE the threshold (e.g., > 0.7):
      ✅ Precision goes UP — we only flag very confident churners
      ⚠️  Recall goes DOWN — we miss more real churners
         → lost revenue, customers leave uncontacted

  For most churn retention programs the cost of a missed churner
  (losing a customer) far exceeds the cost of a false alarm
  (one unnecessary phone call).  Therefore, prefer higher Recall
  even at some cost to Precision.

  ── Why Accuracy is NOT enough ────────────────────────────────────────
  This dataset is ~26 % churn / 74 % no-churn.
  A model that ALWAYS predicts "No Churn" would score ~74 % Accuracy —
  yet it catches ZERO churners (Recall = 0 %).  Selecting a model by
  Accuracy alone on imbalanced data is a classic mistake.

  Instead, use:
    • Recall    → primary business metric (missed churners = lost revenue)
    • F1-score  → balanced metric (penalises extreme Precision or Recall)
    • ROC-AUC   → best overall discriminator, threshold-independent
""")

    print(f"  ── Actual results from your trained models ───────────────────────")
    print(f"  Best ROC-AUC  : {best_roc['Model']:25s}  "
          f"AUC = {best_roc['ROC-AUC']}")
    print(f"  Best Recall   : {best_rec['Model']:25s}  "
          f"Recall = {best_rec['Recall']}")
    print(f"  Best F1-score : {best_f1['Model']:25s}  "
          f"F1 = {best_f1['F1-score']}")
    print(f"  Best Accuracy : {best_acc['Model']:25s}  "
          f"Accuracy = {best_acc['Accuracy']}")

    print(f"""
  ── Recommendation ────────────────────────────────────────────────────
  The model with the highest ROC-AUC ({best_roc['Model']}) is the most
  reliable overall discriminator.  Before deploying, also check:

    1. Is its Recall acceptable?  Can you afford to miss
       {round((1 - best_roc['Recall']) * 100, 1)} % of churners?
    2. Is its Precision acceptable?  Are the extra false alarms
       (loyal customers wrongly flagged) within your retention budget?
    3. If Recall is too low, consider lowering the prediction threshold
       from 0.5 to 0.3-0.4 at serving time — the pipeline's
       predict_proba() output makes this easy to do.
    4. Never redeploy a model chosen purely on Accuracy.
  """)


# ---------------------------------------------------------------------------
# 11.  Main — orchestrates all evaluation steps
# ---------------------------------------------------------------------------
def main():
    """
    Run the full evaluation workflow and generate all reports and charts.

    Steps
    -----
    1.  Reconstruct the identical test set (same seed = same rows as training)
    2.  Load all trained model pipelines from models/
    3.  Compute all metrics on the test set
    4.  Print per-model classification reports
    5.  Plot and save confusion matrix heatmaps
    6.  Plot and save ROC curves (all models together)
    7.  Print and save model comparison table
    8.  Plot and save performance bar chart
    9.  Print evaluation summary and model selection guide
    """
    print("=" * 70)
    print("  Customer Churn Prediction — Model Evaluation")
    print("=" * 70)

    # Step 1 — test set
    print("\n📂  Reconstructing test set …")
    X_test, y_test = load_test_set()

    # Step 2 — load models
    print(f"\n📂  Loading trained pipelines from {MODEL_DIR}/ …")
    pipelines = load_models()

    # Step 3 — compute metrics
    print("\n📊  Computing metrics …")
    metrics_df = compute_metrics(pipelines, X_test, y_test)

    # Step 4 — classification reports
    print("\n📄  Classification reports …")
    print_classification_reports(pipelines, X_test, y_test)

    # Step 5 — confusion matrices
    print(f"\n🖼️   Saving confusion matrix heatmaps …")
    plot_confusion_matrices(pipelines, X_test, y_test)

    # Step 6 — ROC curves
    print(f"\n🖼️   Saving ROC curve chart …")
    plot_roc_curves(pipelines, X_test, y_test)

    # Step 7 — comparison table
    print_comparison_table(metrics_df)

    # Step 8 — performance bar chart
    print(f"\n🖼️   Saving performance bar chart …")
    plot_performance_bar_chart(metrics_df)

    # Step 9 — summary + model selection guide
    print_evaluation_summary(metrics_df)

    print("=" * 70)
    print("  ✅  Evaluation complete!")
    print(f"  Charts saved in  : {FIG_DIR}/")
    print(f"  Comparison table : {REPORT_DIR}/model_comparison.csv")
    print("  Next step → streamlit run app/app.py")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Runs only when executed directly:  py src/evaluate.py
    # Importing evaluate.py from another script does NOT trigger main().
    main()
