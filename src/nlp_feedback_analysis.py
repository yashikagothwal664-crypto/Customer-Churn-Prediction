"""
nlp_feedback_analysis.py
========================
⚠️  OPTIONAL MODULE — completely independent of the churn prediction pipeline.
    The main pipeline (preprocessing.py, train.py, evaluate.py, app/app.py)
    does NOT import or depend on this file.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️  IMPORTANT: ALL FEEDBACK TEXT IN THIS FILE IS ILLUSTRATIVE / SYNTHETIC.
    It was written by the developer to demonstrate NLP techniques.
    It is NOT real customer data, NOT from any survey or CRM system,
    and NOT representative of any actual telecom company's customers.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

What this module does
---------------------
  1. Text cleaning      — remove punctuation, digits, extra whitespace
  2. Lowercasing        — normalise capitalisation
  3. Tokenisation       — split sentences into individual words
  4. Stopword removal   — drop common words that carry no meaning
  5. TF-IDF vectorisation — convert cleaned text to numbers
  6. Sentiment classification — label each review as Positive or Negative
  7. Visualisations     — word cloud, TF-IDF bar chart, sentiment chart

What NLP has to do with churn
------------------------------
Structured data (the columns in our CSV) tells us WHAT a customer did —
their contract, their charges, how long they stayed.  Unstructured text
(customer reviews, support tickets, survey comments) can tell us WHY.
Analysing feedback sentiment can reveal drivers of dissatisfaction before
a customer officially cancels — giving the retention team an earlier signal.

Prerequisites
-------------
  pip install nltk==3.8.1 wordcloud
  Then run ONCE in a Python session before this script:
      import nltk
      nltk.download('punkt')
      nltk.download('punkt_tab')
      nltk.download('stopwords')

Run from the project root:
    py src/nlp_feedback_analysis.py
"""

# ---------------------------------------------------------------------------
# 0.  Imports
# ---------------------------------------------------------------------------
import os
import re
import string
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # save to file without needing a display
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# NLP libraries — only imported if available; graceful error if missing
try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus   import stopwords
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("⚠️  nltk not installed.  Run:  pip install nltk==3.8.1")

# TF-IDF and classification come from scikit-learn (already in requirements)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model            import LogisticRegression
from sklearn.model_selection         import train_test_split
from sklearn.metrics                 import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from sklearn.pipeline import Pipeline

# WordCloud is optional — the script works without it
try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False
    print("ℹ️  wordcloud not installed.  Word cloud chart will be skipped.")
    print("   Install with:  pip install wordcloud")


# ---------------------------------------------------------------------------
# 1.  Paths
# ---------------------------------------------------------------------------
FIG_DIR = os.path.join("reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 2.  Illustrative sample feedback dataset
# ---------------------------------------------------------------------------
# ⚠️  ALL ENTRIES BELOW ARE SYNTHETIC / MADE-UP.
#    They were written by the developer solely to illustrate NLP steps.
#    They are NOT real customer reviews, NOT from any database, and
#    NOT statistically representative of telecom customer opinions.

ILLUSTRATIVE_FEEDBACK = [
    # ── Positive examples ──────────────────────────────────────────────
    ("Great service overall! The network coverage is excellent.",              1),
    ("Customer support was very helpful and resolved my issue quickly.",       1),
    ("I love the new data plan — unlimited browsing at a fair price.",         1),
    ("Setup was easy and the signal strength is consistently strong.",         1),
    ("Bills are clear and transparent — no hidden charges.",                   1),
    ("The app is very user-friendly and I can manage everything online.",      1),
    ("Fast internet speed even during peak hours. Very happy!",                1),
    ("Upgraded my plan last month and the experience has been smooth.",        1),
    ("The loyalty rewards program is a nice touch. Keeps me staying.",         1),
    ("Tech support walked me through the router setup patiently. Great job!",  1),
    ("Network outages are rare and when they happen they fix it fast.",        1),
    ("International roaming worked perfectly on my last trip abroad.",         1),
    ("Good value for money compared to other providers I have tried.",         1),
    ("The online chat support is quick and always gets me the right answer.",  1),
    ("Really happy with the upgrade. Speeds are noticeably better.",           1),

    # ── Negative examples ──────────────────────────────────────────────
    ("The internet keeps dropping. This is completely unacceptable.",          0),
    ("I have been overcharged twice this year. Very disappointed.",            0),
    ("Customer service made me wait 45 minutes only to transfer me again.",    0),
    ("The network is terrible in my area. Thinking about switching.",          0),
    ("Bills are confusing and full of unexpected fees. Very frustrating.",     0),
    ("The contract renewal process is a nightmare. Too much paperwork.",       0),
    ("Speed is way below what was advertised. Feeling cheated.",               0),
    ("Support team was rude and could not solve my issue after three calls.",  0),
    ("The outage last week lasted two days with no explanation from the company.", 0),
    ("Promised a discount that never appeared on my bill. Very annoying.",     0),
    ("Constant buffering even at night. The service is unreliable.",           0),
    ("Trying to cancel is deliberately made difficult. I feel trapped.",       0),
    ("Mobile data stops working whenever I leave the city center.",            0),
    ("The app crashes every time I try to pay my bill online.",                0),
    ("Absolutely the worst customer service I have experienced anywhere.",     0),
]

# Column names for the DataFrame we build from the list above
FEEDBACK_COLUMNS = ["feedback_text", "sentiment"]
# sentiment: 1 = Positive,  0 = Negative


# ---------------------------------------------------------------------------
# 3.  Build DataFrame and explain the data
# ---------------------------------------------------------------------------
def build_feedback_dataframe() -> pd.DataFrame:
    """
    Convert the illustrative feedback list into a pandas DataFrame.

    ⚠️  Reminder: all text entries are synthetic and illustrative only.

    Returns
    -------
    pd.DataFrame with columns ['feedback_text', 'sentiment']
        sentiment  1 = Positive,  0 = Negative
    """
    df = pd.DataFrame(ILLUSTRATIVE_FEEDBACK, columns=FEEDBACK_COLUMNS)

    print("━" * 65)
    print("  ⚠️  ILLUSTRATIVE DATA NOTICE")
    print("━" * 65)
    print("  All feedback text in this module is SYNTHETIC.")
    print("  It was written by the developer to demonstrate NLP steps.")
    print("  It is NOT real customer data from any survey or CRM system.")
    print("━" * 65)

    pos = (df["sentiment"] == 1).sum()
    neg = (df["sentiment"] == 0).sum()
    print(f"\n📋  Dataset built:")
    print(f"    Total reviews   : {len(df)}")
    print(f"    Positive (1)    : {pos}")
    print(f"    Negative (0)    : {neg}")
    print(f"\n  First 3 rows:")
    print(df.head(3).to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# 4.  Text cleaning
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Apply basic text cleaning to a single string.

    What is text cleaning?
    ----------------------
    Raw text is noisy — it contains punctuation, digits, extra spaces,
    and inconsistent capitalisation.  Cleaning produces a uniform format
    that the later NLP steps can process reliably.

    Steps applied
    -------------
    1. Lowercase
       "Great Service" → "great service"
       Why? So "Great" and "great" are treated as the same word.

    2. Remove digits
       "waited 45 minutes" → "waited  minutes"
       Why? Numbers rarely carry sentiment meaning.

    3. Remove punctuation
       "unacceptable!" → "unacceptable"
       Why? Punctuation breaks tokenisation and adds noise.

    4. Collapse extra whitespace
       "great   service" → "great service"
       Why? Removing digits/punctuation can leave double spaces.

    Parameters
    ----------
    text : str  — raw feedback string

    Returns
    -------
    str  — cleaned string (lowercase, no digits, no punctuation)
    """
    # Step 1: lowercase
    text = text.lower()

    # Step 2: remove digits (0-9)
    text = re.sub(r"\d+", "", text)

    # Step 3: remove punctuation using Python's string.punctuation constant
    # string.punctuation = !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Step 4: collapse multiple spaces into one, strip leading/trailing space
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ---------------------------------------------------------------------------
# 5.  Tokenisation
# ---------------------------------------------------------------------------
def tokenise(text: str) -> list:
    """
    Split a cleaned string into a list of individual word tokens.

    What is tokenisation?
    ---------------------
    NLP algorithms cannot work directly on sentences — they need individual
    words (called 'tokens') as their inputs.  Tokenisation is simply the
    step of splitting "great service" into ["great", "service"].

    We use NLTK's word_tokenize which handles edge cases like contractions
    ("can't" → ["ca", "n't"]) better than a plain str.split().

    If NLTK is not available, we fall back to str.split() — simpler but
    still functional for most cases.

    Parameters
    ----------
    text : str  — cleaned text string

    Returns
    -------
    list[str]  — list of word tokens
    """
    if NLTK_AVAILABLE:
        return word_tokenize(text)       # NLTK-aware tokenisation
    else:
        return text.split()              # simple fallback


# ---------------------------------------------------------------------------
# 6.  Stopword removal
# ---------------------------------------------------------------------------
def remove_stopwords(tokens: list, language: str = "english") -> list:
    """
    Remove common words that carry no useful meaning (stopwords).

    What are stopwords?
    -------------------
    Words like "the", "is", "and", "I", "a", "very" appear in almost
    every sentence regardless of sentiment.  They add noise without
    adding signal.  Removing them lets the model focus on the words
    that actually indicate positive or negative sentiment, like
    "excellent", "terrible", "overcharged", "helpful".

    Example
    -------
    Before: ["the", "internet", "keeps", "dropping", "this", "is", "unacceptable"]
    After:  ["internet", "keeps", "dropping", "unacceptable"]

    Parameters
    ----------
    tokens   : list[str]  — word tokens from tokenise()
    language : str        — stopword language (default "english")

    Returns
    -------
    list[str]  — tokens with stopwords removed
    """
    if NLTK_AVAILABLE:
        stop_words = set(stopwords.words(language))
    else:
        # Minimal fallback stopword list if NLTK is unavailable
        stop_words = {
            "i", "me", "my", "the", "a", "an", "and", "is", "it",
            "in", "to", "of", "for", "on", "are", "was", "this",
            "that", "with", "have", "been", "has", "at", "by", "be",
            "very", "so", "just", "but", "or", "not", "can", "do",
            "all", "about", "as", "from", "they", "we", "he", "she",
        }
    return [token for token in tokens if token not in stop_words]


# ---------------------------------------------------------------------------
# 7.  Full preprocessing pipeline for one text string
# ---------------------------------------------------------------------------
def preprocess(text: str) -> str:
    """
    Apply the complete NLP preprocessing chain to one feedback string
    and return the result as a single cleaned, joined string.

    Chain: clean → tokenise → remove stopwords → rejoin

    Why rejoin into a string?
    -------------------------
    TfidfVectorizer (the next step) expects strings as input, not lists
    of tokens.  So after removing stopwords we join the token list back
    into a space-separated string.

    Parameters
    ----------
    text : str  — raw feedback string

    Returns
    -------
    str  — preprocessed string ready for TF-IDF vectorisation
    """
    cleaned = clean_text(text)
    tokens  = tokenise(cleaned)
    tokens  = remove_stopwords(tokens)
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 8.  TF-IDF vectorisation explanation + build
# ---------------------------------------------------------------------------
def explain_tfidf() -> None:
    """
    Print a plain-English explanation of TF-IDF for a beginner.

    TF-IDF is printed here as educational output — the actual
    TfidfVectorizer is built inside build_classifier_pipeline().
    """
    print("""
  ── What is TF-IDF? ───────────────────────────────────────────────────

  Computers cannot read words — they can only process numbers.
  TF-IDF converts each piece of text into a row of numbers (a vector)
  that represents how important each word is in that document.

  TF  = Term Frequency
        How often does a word appear in THIS review?
        "unacceptable" appearing 3 times in a short review is significant.

  IDF = Inverse Document Frequency
        How rare is the word across ALL reviews?
        "the" appears in every review → low IDF → almost ignored.
        "overcharged" appears in few reviews → high IDF → very important.

  TF-IDF score = TF × IDF
        A word scores high if it appears often in one document
        but rarely across all documents.
        This makes the score a good proxy for 'how distinctive is
        this word for this specific review?'

  Example
  -------
  Review: "bills are confusing and full of unexpected fees"
  After preprocessing: "bills confusing full unexpected fees"

  TF-IDF might assign:
    "bills"      → 0.42  (appears here, appears in some other reviews)
    "confusing"  → 0.61  (more distinctive — fewer reviews use it)
    "unexpected" → 0.68  (quite distinctive — signals dissatisfaction)
    "fees"       → 0.55  (fairly distinctive for negative reviews)
    "full"       → 0.21  (common word — lower weight)

  The final vector for this review is these numbers in a fixed-width
  array — one slot per word in the entire vocabulary.  Most slots = 0
  (the word doesn't appear here).  This creates a 'sparse' matrix.
  """)


# ---------------------------------------------------------------------------
# 9.  Build sentiment classifier pipeline
# ---------------------------------------------------------------------------
def build_classifier_pipeline() -> Pipeline:
    """
    Build a scikit-learn Pipeline that chains TF-IDF and Logistic Regression.

    Why bundle them in a Pipeline?
    ------------------------------
    A Pipeline ensures TF-IDF is fitted only on training data
    (preventing data leakage) and that the same transformation is
    applied at prediction time — exactly the same anti-leakage design
    used in the main churn prediction pipeline.

    TfidfVectorizer settings
    ------------------------
    max_features=500
        Only keep the 500 most important words in the vocabulary.
        Our dataset is tiny (30 reviews) so we keep it small.

    ngram_range=(1, 2)
        Include both single words ('terrible') AND two-word phrases
        ('customer service', 'internet dropping').
        Two-word phrases often carry more meaning than single words alone.

    min_df=1
        Include a word even if it only appears in one document.
        (For a 30-row dataset, min_df=2 would discard too many words.)

    LogisticRegression
    ------------------
    A simple, interpretable linear classifier — the same one used in the
    main churn pipeline.  It learns a weight for each TF-IDF feature:
    positive weight → word is associated with positive sentiment,
    negative weight → word is associated with negative sentiment.

    Returns
    -------
    sklearn.pipeline.Pipeline  (unfitted)
    """
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=500,
                ngram_range=(1, 2),     # unigrams + bigrams
                min_df=1,
                sublinear_tf=True,      # apply log(1 + TF) to dampen very high counts
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight="balanced",   # handles equal class sizes here
            ),
        ),
    ])
    return pipeline


# ---------------------------------------------------------------------------
# 10.  Train and evaluate the sentiment classifier
# ---------------------------------------------------------------------------
def train_and_evaluate_sentiment(df: pd.DataFrame):
    """
    Preprocess text, train the sentiment classifier, and evaluate it.

    Dataset size note
    -----------------
    We have only 30 synthetic reviews (15 positive, 15 negative).
    With a 70/30 split that gives ~21 training rows and ~9 test rows.
    On such a small dataset, accuracy fluctuates significantly — a
    single misclassified review changes accuracy by ~11 %.
    This is an illustration of the NLP workflow, not a production model.
    A real application would use thousands of genuine customer reviews.

    Parameters
    ----------
    df : pd.DataFrame  — from build_feedback_dataframe()

    Returns
    -------
    pipeline   : fitted Pipeline
    X_test_raw : list[str]   — raw (un-preprocessed) test texts
    y_test     : pd.Series   — ground-truth labels
    y_pred     : np.ndarray  — predicted labels
    report_df  : pd.DataFrame — per-review predictions
    """
    print("\n" + "─" * 65)
    print("  Step 5 — TF-IDF vectorisation")
    print("─" * 65)
    explain_tfidf()

    # Preprocess all texts
    print("  Applying preprocessing chain (clean → tokenise → remove stopwords) …")
    df = df.copy()
    df["processed_text"] = df["feedback_text"].apply(preprocess)

    print("\n  Sample preprocessed texts:")
    for _, row in df.sample(4, random_state=42).iterrows():
        label = "Positive" if row["sentiment"] == 1 else "Negative"
        print(f"    [{label}]")
        print(f"      Raw      : {row['feedback_text']}")
        print(f"      Processed: {row['processed_text']}")

    # Train / test split
    # stratify=sentiment keeps the 50/50 ratio in both halves
    X_train, X_test, y_train, y_test = train_test_split(
        df["processed_text"],
        df["sentiment"],
        test_size=0.30,
        random_state=42,
        stratify=df["sentiment"],
    )
    print(f"\n  Train reviews: {len(X_train)}  |  Test reviews: {len(X_test)}")

    # Build and fit pipeline
    print("\n  Fitting TF-IDF + Logistic Regression on training data …")
    pipeline = build_classifier_pipeline()
    pipeline.fit(X_train, y_train)

    # Predict on test set
    y_pred   = pipeline.predict(X_test)
    y_proba  = pipeline.predict_proba(X_test)[:, 1]   # P(Positive)
    acc      = accuracy_score(y_test, y_pred)

    print(f"\n  Test-set accuracy: {acc:.2%}")
    print(f"\n  Classification Report (test set):")
    print(classification_report(
        y_test, y_pred,
        target_names=["Negative (0)", "Positive (1)"],
        zero_division=0,
    ))

    # Build a readable prediction table
    # Map back to raw (un-preprocessed) texts for readability
    raw_test_texts = df.loc[X_test.index, "feedback_text"].tolist()
    report_df = pd.DataFrame({
        "feedback_text":    raw_test_texts,
        "actual_sentiment": ["Positive" if v == 1 else "Negative"
                             for v in y_test.tolist()],
        "predicted":        ["Positive" if v == 1 else "Negative"
                             for v in y_pred],
        "p_positive":       [round(p, 3) for p in y_proba],
        "correct":          ["✅" if a == b else "❌"
                             for a, b in zip(y_test.tolist(), y_pred)],
    })

    print("\n  Per-review predictions on test set:")
    print("  ⚠️  These rows are from the ILLUSTRATIVE dataset, not real data.")
    print(report_df.to_string(index=False))

    return pipeline, raw_test_texts, y_test, y_pred, report_df


# ---------------------------------------------------------------------------
# 11.  Show the most important TF-IDF features per class
# ---------------------------------------------------------------------------
def print_top_features(pipeline: Pipeline, n: int = 10) -> None:
    """
    Display the words with the highest positive and negative weights.

    What does 'feature weight' mean?
    ---------------------------------
    After training, Logistic Regression assigns a coefficient (weight)
    to every word in the vocabulary:
      • Large positive weight → this word strongly predicts Positive sentiment
      • Large negative weight → this word strongly predicts Negative sentiment
      • Weight near 0        → this word is not useful for classification

    This tells us which words the model learned are most indicative of
    happy vs unhappy customers — useful business insight.

    Parameters
    ----------
    pipeline : fitted Pipeline
    n        : int  — number of top features to show per class (default 10)
    """
    vectoriser  = pipeline.named_steps["tfidf"]
    classifier  = pipeline.named_steps["classifier"]
    feature_names = vectoriser.get_feature_names_out()
    coefficients  = classifier.coef_[0]   # one array of weights for binary classification

    # Sort by coefficient value
    top_positive_idx = np.argsort(coefficients)[-n:][::-1]
    top_negative_idx = np.argsort(coefficients)[:n]

    print("\n" + "─" * 65)
    print("  Top words / phrases by learned weight")
    print("─" * 65)
    print(f"\n  {'Positive sentiment words':35s}  Weight")
    print("  " + "─" * 45)
    for idx in top_positive_idx:
        print(f"  {'  ' + feature_names[idx]:35s}  {coefficients[idx]:+.4f}")

    print(f"\n  {'Negative sentiment words':35s}  Weight")
    print("  " + "─" * 45)
    for idx in top_negative_idx:
        print(f"  {'  ' + feature_names[idx]:35s}  {coefficients[idx]:+.4f}")

    print("\n  ⚠️  Weights are learned from the illustrative dataset only.")
    print("       They reflect patterns in synthetic text, not real customers.")


# ---------------------------------------------------------------------------
# 12.  Visualisations
# ---------------------------------------------------------------------------

def plot_sentiment_distribution(df: pd.DataFrame, fig_dir: str = FIG_DIR) -> None:
    """
    Bar chart showing how many Positive vs Negative reviews are in the
    illustrative dataset.

    File saved
    ----------
    reports/figures/nlp_sentiment_distribution.png
    """
    counts = df["sentiment"].value_counts().sort_index()
    labels = ["Negative", "Positive"]
    colours = ["#e74c3c", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colours, edgecolor="black", linewidth=0.7)

    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            str(count),
            ha="center", fontsize=12, fontweight="bold",
        )

    ax.set_title(
        "Sentiment Distribution\n(⚠️ Illustrative data — NOT real customers)",
        fontsize=11, fontweight="bold",
    )
    ax.set_ylabel("Number of Reviews")
    ax.set_ylim(0, counts.max() * 1.25)

    plt.tight_layout()
    path = os.path.join(fig_dir, "nlp_sentiment_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  💾  Saved → {path}")


def plot_top_tfidf_features(
    pipeline: Pipeline,
    n: int = 12,
    fig_dir: str = FIG_DIR,
) -> None:
    """
    Horizontal bar chart of the top N positive and negative TF-IDF
    feature weights learned by Logistic Regression.

    Why is this useful?
    -------------------
    It makes the model interpretable — a data scientist or business
    analyst can inspect which words drive each prediction and verify
    they make intuitive sense.  If nonsense words have high weight, it
    signals the training data has a problem.

    File saved
    ----------
    reports/figures/nlp_top_tfidf_features.png
    """
    vectoriser    = pipeline.named_steps["tfidf"]
    classifier    = pipeline.named_steps["classifier"]
    feature_names = vectoriser.get_feature_names_out()
    coefficients  = classifier.coef_[0]

    top_pos_idx = np.argsort(coefficients)[-n:]
    top_neg_idx = np.argsort(coefficients)[:n]
    all_idx     = np.concatenate([top_neg_idx, top_pos_idx])

    words  = [feature_names[i] for i in all_idx]
    coefs  = [coefficients[i]  for i in all_idx]
    colours = ["#e74c3c" if c < 0 else "#2ecc71" for c in coefs]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(words, coefs, color=colours, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(
        f"Top {n} Positive & Negative TF-IDF Feature Weights\n"
        "(⚠️ Learned from illustrative data — not real customers)",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlabel("Logistic Regression Coefficient\n"
                  "(positive = predicts Positive sentiment, negative = predicts Negative)")
    plt.tight_layout()
    path = os.path.join(fig_dir, "nlp_top_tfidf_features.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  💾  Saved → {path}")


def plot_wordcloud(df: pd.DataFrame, fig_dir: str = FIG_DIR) -> None:
    """
    Generate word clouds for positive and negative reviews side by side.

    What is a word cloud?
    ---------------------
    A visual where the size of each word reflects how often it appears
    in the text.  Bigger word = more frequent.  It gives an instant
    overview of the vocabulary used in each sentiment group.

    File saved
    ----------
    reports/figures/nlp_wordclouds.png

    If the wordcloud library is not installed, this function is skipped.
    Install with:  pip install wordcloud
    """
    if not WORDCLOUD_AVAILABLE:
        print("  ⚠️  wordcloud not installed — skipping word cloud chart.")
        return

    pos_text = " ".join(
        df[df["sentiment"] == 1]["feedback_text"].apply(preprocess)
    )
    neg_text = " ".join(
        df[df["sentiment"] == 0]["feedback_text"].apply(preprocess)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, text, title, bg, cmap in [
        (axes[0], pos_text, "Positive Reviews", "#eafaf1", "Greens"),
        (axes[1], neg_text, "Negative Reviews", "#fdedec", "Reds"),
    ]:
        wc = WordCloud(
            width=600, height=400,
            background_color=bg,
            colormap=cmap,
            max_words=60,
            random_state=42,
        ).generate(text if text.strip() else "no text")
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(
            f"{title}\n(⚠️ Illustrative data)",
            fontsize=11, fontweight="bold",
        )
        ax.axis("off")

    plt.suptitle(
        "Word Clouds — Most Frequent Words per Sentiment Group",
        fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    path = os.path.join(fig_dir, "nlp_wordclouds.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  💾  Saved → {path}")


def plot_confusion_matrix(
    y_test: pd.Series,
    y_pred: np.ndarray,
    fig_dir: str = FIG_DIR,
) -> None:
    """
    Heatmap of the confusion matrix for the sentiment classifier.

    Reading the matrix
    ------------------
    Rows = actual sentiment,  Columns = predicted sentiment.
    Main diagonal (top-left, bottom-right) = correct predictions.
    Off-diagonal = mistakes the model made.

    File saved
    ----------
    reports/figures/nlp_confusion_matrix.png
    """
    cm     = confusion_matrix(y_test, y_pred)
    labels = ["Negative", "Positive"]

    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(
        cm,
        annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, ax=ax,
    )
    ax.set_title(
        "Sentiment Confusion Matrix\n(⚠️ Illustrative data)",
        fontsize=10, fontweight="bold",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(fig_dir, "nlp_confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  💾  Saved → {path}")


# ---------------------------------------------------------------------------
# 13.  Predict sentiment on new (hypothetical) inputs
# ---------------------------------------------------------------------------
def predict_new_feedback(pipeline: Pipeline, new_texts: list) -> pd.DataFrame:
    """
    Demonstrate how to use the trained pipeline on completely new text.

    ⚠️  The 'new_texts' below are also illustrative — they were written
        to show the prediction API working, NOT sourced from real data.

    Parameters
    ----------
    pipeline  : fitted Pipeline
    new_texts : list[str]  — raw text strings to classify

    Returns
    -------
    pd.DataFrame  — input text + predicted sentiment + probability
    """
    processed  = [preprocess(t) for t in new_texts]
    predictions = pipeline.predict(processed)
    probabilities = pipeline.predict_proba(processed)[:, 1]  # P(Positive)

    results = pd.DataFrame({
        "input_text":    new_texts,
        "prediction":    ["Positive" if p == 1 else "Negative" for p in predictions],
        "p_positive":    [round(p, 3) for p in probabilities],
        "p_negative":    [round(1 - p, 3) for p in probabilities],
    })
    return results


# ---------------------------------------------------------------------------
# 14.  Main — runs all NLP steps in sequence
# ---------------------------------------------------------------------------
def main():
    """
    Execute the complete NLP feedback analysis workflow.

    Steps
    -----
    1.  Build the illustrative DataFrame
    2.  Walk through each NLP concept with a printed example
    3.  Train the sentiment classifier
    4.  Show top features (most informative words per class)
    5.  Demonstrate prediction on new hypothetical inputs
    6.  Save all charts to reports/figures/
    """
    print("=" * 65)
    print("  Customer Churn Project — Optional NLP Module")
    print("  Feedback Sentiment Analysis")
    print("=" * 65)
    print("  ⚠️  STANDALONE MODULE — does NOT affect the main pipeline.")
    print("  ⚠️  ALL FEEDBACK TEXT IS SYNTHETIC / ILLUSTRATIVE.")

    # ── Step 1: Data ────────────────────────────────────────────────────
    print("\n" + "─" * 65)
    print("  Step 1 — Illustrative feedback dataset")
    print("─" * 65)
    df = build_feedback_dataframe()

    # ── Step 2: Text cleaning ───────────────────────────────────────────
    print("\n" + "─" * 65)
    print("  Step 2 — Text cleaning")
    print("─" * 65)
    print("""
  What is text cleaning?
  Computers treat 'Service!' and 'service' as completely different tokens
  because they differ in case and punctuation.  Cleaning makes the text
  uniform so the same word is always recognised as the same word.

  We apply:
    • Lowercase conversion      "GREAT" → "great"
    • Digit removal             "45 minutes" → " minutes"
    • Punctuation removal       "unacceptable!" → "unacceptable"
    • Whitespace normalisation  "great  service" → "great service"
  """)

    sample_raw = df["feedback_text"].iloc[15]   # first negative example
    sample_clean = clean_text(sample_raw)
    print(f"  Example:")
    print(f"    Raw    : {sample_raw}")
    print(f"    Cleaned: {sample_clean}")

    # ── Step 3: Tokenisation ────────────────────────────────────────────
    print("\n" + "─" * 65)
    print("  Step 3 — Tokenisation")
    print("─" * 65)
    print("""
  What is tokenisation?
  A string is one long sequence of characters.  Tokenisation splits it
  into individual words (tokens) so we can count them, measure their
  frequency, and feed them into a model.

  "great service overall" → ["great", "service", "overall"]
  """)
    sample_tokens = tokenise(sample_clean)
    print(f"  Tokens: {sample_tokens}")

    # ── Step 4: Stopword removal ────────────────────────────────────────
    print("\n" + "─" * 65)
    print("  Step 4 — Stopword removal")
    print("─" * 65)
    print("""
  What are stopwords?
  Words like "the", "is", "and", "I" appear in every sentence and carry
  no sentiment signal.  Removing them reduces noise and helps the model
  focus on meaningful words like "excellent", "overcharged", "terrible".
  """)
    sample_filtered = remove_stopwords(sample_tokens)
    print(f"  Before: {sample_tokens}")
    print(f"  After : {sample_filtered}")

    # ── Steps 5-6: TF-IDF + train ───────────────────────────────────────
    pipeline, raw_test, y_test, y_pred, report_df = train_and_evaluate_sentiment(df)

    # ── Step 7: Top features ────────────────────────────────────────────
    print_top_features(pipeline, n=10)

    # ── Step 8: New predictions ─────────────────────────────────────────
    print("\n" + "─" * 65)
    print("  Step 7 — Predicting sentiment on new hypothetical inputs")
    print("─" * 65)
    print("  ⚠️  Inputs below are hypothetical examples, not real data.")

    # These four strings are hypothetical demonstration inputs
    new_examples = [
        "The network coverage is fantastic and the price is very reasonable.",
        "I have had nothing but problems — slow speeds and rude support staff.",
        "Switched last month and I am very satisfied so far.",
        "The billing department made a mistake and refused to fix it.",
    ]

    predictions = predict_new_feedback(pipeline, new_examples)
    print("\n  Predictions:")
    print(predictions.to_string(index=False))

    # ── Step 9: Charts ──────────────────────────────────────────────────
    print("\n" + "─" * 65)
    print("  Step 8 — Saving charts")
    print("─" * 65)
    plot_sentiment_distribution(df)
    plot_top_tfidf_features(pipeline)
    plot_wordcloud(df)
    plot_confusion_matrix(y_test, y_pred)

    # ── Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ✅  NLP module complete!")
    print("=" * 65)
    print(f"""
  Charts saved to reports/figures/:
    • nlp_sentiment_distribution.png
    • nlp_top_tfidf_features.png
    • nlp_wordclouds.png          (if wordcloud library is installed)
    • nlp_confusion_matrix.png

  NLP concepts covered:
    ✔  Text cleaning          (lowercase, remove digits & punctuation)
    ✔  Tokenisation           (split sentence → word list)
    ✔  Stopword removal       (drop "the", "is", "and" etc.)
    ✔  TF-IDF vectorisation   (convert text to numbers)
    ✔  Sentiment classification (Logistic Regression on TF-IDF features)
    ✔  Feature interpretation  (which words drive each prediction)

  ⚠️  Reminder: all feedback text used here is SYNTHETIC.
       To use this module in production, replace ILLUSTRATIVE_FEEDBACK
       with real customer feedback from your CRM or survey system.

  How this connects to churn prediction:
    Negative sentiment in feedback can be an EARLY WARNING signal.
    A customer expressing frustration may churn before their contract
    renewal — combining sentiment scores with structured features
    (tenure, charges, contract type) in a future model could improve
    churn Recall further.
  """)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Runs only when executed directly:  py src/nlp_feedback_analysis.py
    # Importing this module from another file does NOT trigger main().

    # Check NLTK data is available before running
    if NLTK_AVAILABLE:
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            print("📥  Downloading required NLTK data packages …")
            nltk.download("punkt",      quiet=True)
            nltk.download("punkt_tab",  quiet=True)
            nltk.download("stopwords",  quiet=True)
            print("✅  NLTK data ready.")
    main()
