import os
import re
import string
import pickle
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

# ──────────────────────────────────────────────
# 1. Configuration
# ──────────────────────────────────────────────
DATASETS_DIR = os.path.join(os.path.dirname(__file__), "datasets")
FAKE_CSV     = os.path.join(DATASETS_DIR, "Fake.csv")
TRUE_CSV     = os.path.join(DATASETS_DIR, "True.csv")

MODEL_PATH       = os.path.join(os.path.dirname(__file__), "model.pkl")
VECTORIZER_PATH  = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")
STATS_PATH       = os.path.join(os.path.dirname(__file__), "model_stats.json")

# ──────────────────────────────────────────────
# 2. Text Preprocessing
# ──────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Lowercase, remove URLs, punctuation, digits, and extra whitespace.
    This MUST match the preprocessing done at prediction time (utils/preprocess.py).
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove digits
    text = re.sub(r"\d+", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ──────────────────────────────────────────────
# 3. Load & Merge Datasets
# ──────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    print("[INFO] Loading datasets …")

    if not os.path.exists(FAKE_CSV):
        raise FileNotFoundError(f"Missing dataset: {FAKE_CSV}")
    if not os.path.exists(TRUE_CSV):
        raise FileNotFoundError(f"Missing dataset: {TRUE_CSV}")

    df_fake = pd.read_csv(FAKE_CSV)
    df_true = pd.read_csv(TRUE_CSV)

    # Assign labels: Fake → 0, Real → 1
    df_fake["label"] = 0
    df_true["label"] = 1

    df = pd.concat([df_fake, df_true], ignore_index=True)

    # Combine 'title' + 'text' columns if they exist
    text_col = []
    for col in ["title", "text", "content", "article"]:
        if col in df.columns:
            text_col.append(col)

    if text_col:
        df["combined"] = df[text_col].fillna("").agg(" ".join, axis=1)
    else:
        # Fall back to first string column
        str_cols = df.select_dtypes(include="object").columns.tolist()
        str_cols = [c for c in str_cols if c != "label"]
        if not str_cols:
            raise ValueError("Could not find a usable text column in the datasets.")
        df["combined"] = df[str_cols].fillna("").agg(" ".join, axis=1)

    print(f"[INFO] Total samples → {len(df):,}  "
          f"(Fake: {(df.label==0).sum():,}, Real: {(df.label==1).sum():,})")
    return df[["combined", "label"]]


# ──────────────────────────────────────────────
# 4. Train
# ──────────────────────────────────────────────
def train():
    df = load_data()

    print("[INFO] Cleaning text …")
    df["combined"] = df["combined"].apply(clean_text)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    X = df["combined"].values
    y = df["label"].values

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF
    print("[INFO] Fitting TF-IDF vectorizer …")
    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    # Logistic Regression
    print("[INFO] Training Logistic Regression …")
    model = LogisticRegression(
        max_iter=1000,
        C=5.0,
        solver="lbfgs",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train_tfidf, y_train)

    # Evaluate
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[RESULT] Test Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

    # Build per-class stats for JSON
    p, r, f, s = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1])
    per_class = [
        {"label": "Fake", "precision": round(float(p[0]),4), "recall": round(float(r[0]),4), "f1": round(float(f[0]),4), "support": int(s[0])},
        {"label": "Real", "precision": round(float(p[1]),4), "recall": round(float(r[1]),4), "f1": round(float(f[1]),4), "support": int(s[1])},
    ]

    # Save artefacts
    with open(MODEL_PATH, "wb") as f_:
        pickle.dump(model, f_)
    with open(VECTORIZER_PATH, "wb") as f_:
        pickle.dump(vectorizer, f_)

    # Save training stats
    df_all = pd.read_csv(FAKE_CSV)
    df_all2 = pd.read_csv(TRUE_CSV)
    stats = {
        "accuracy":      round(acc * 100, 2),
        "total_samples": int(len(X_train) + len(X_test)),
        "train_samples": int(len(X_train)),
        "test_samples":  int(len(X_test)),
        "fake_samples":  int(len(df_all)),
        "real_samples":  int(len(df_all2)),
        "per_class":     per_class,
        "model":         "Logistic Regression",
        "vectorizer":    "TF-IDF (50 000 features, bigrams)",
        "manual_predictions": [],
    }
    with open(STATS_PATH, "w") as f_:
        json.dump(stats, f_, indent=2)

    print(f"[INFO] Saved model      → {MODEL_PATH}")
    print(f"[INFO] Saved vectorizer → {VECTORIZER_PATH}")
    print(f"[INFO] Saved stats      → {STATS_PATH}")


# ──────────────────────────────────────────────
# 5. Optional: manual_testing.csv evaluation
# ──────────────────────────────────────────────
def evaluate_manual():
    manual_csv = os.path.join(DATASETS_DIR, "manual_testing.csv")
    if not os.path.exists(manual_csv):
        print("[SKIP] manual_testing.csv not found.")
        return

    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        print("[SKIP] Model not found; run train() first.")
        return

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    df = pd.read_csv(manual_csv)
    # Detect text column
    text_cols = [c for c in df.columns if c.lower() in ("text", "content", "article", "title", "combined")]
    label_cols = [c for c in df.columns if c.lower() == "label"]

    if not text_cols:
        print("[WARN] No recognisable text column in manual_testing.csv")
        return

    df["combined"] = df[text_cols].fillna("").agg(" ".join, axis=1)
    df["combined"] = df["combined"].apply(clean_text)

    X = vectorizer.transform(df["combined"].values)
    preds = model.predict(X)

    if label_cols:
        labels = df[label_cols[0]].values
        acc = accuracy_score(labels, preds)
        print(f"[MANUAL TEST] Accuracy: {acc * 100:.2f}%")
        print(classification_report(labels, preds, target_names=["Fake", "Real"]))
        manual_preds = [{"index": i+1, "prediction": "Real" if p == 1 else "Fake"}
                        for i, p in enumerate(preds)]
    else:
        labels_str = ["Real" if p == 1 else "Fake" for p in preds]
        print("[MANUAL TEST] Predictions (no ground-truth labels available):")
        for i, lbl in enumerate(labels_str):
            print(f"  Sample {i+1}: {lbl}")
        manual_preds = [{"index": i+1, "prediction": lbl}
                        for i, lbl in enumerate(labels_str)]

    # Persist manual predictions into model_stats.json
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH, "r") as f_:
            stats = json.load(f_)
        stats["manual_predictions"] = manual_preds
        with open(STATS_PATH, "w") as f_:
            json.dump(stats, f_, indent=2)
        print(f"[INFO] Updated manual predictions → {STATS_PATH}")


if __name__ == "__main__":
    train()
    evaluate_manual()
