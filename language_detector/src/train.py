"""
train.py
--------
Train language detection models, evaluate them, pick the best, and save it.

Usage:
    python src/train.py

What it does:
    1. Loads  data/dataset.csv
    2. Cleans every sentence with preprocess.clean_text()
    3. Converts text → TF-IDF character n-gram features
    4. Splits 80% train / 20% test
    5. Trains three models: Naive Bayes, Logistic Regression, LinearSVC
    6. Prints classification report for each
    7. Auto-selects the best model by accuracy
    8. Saves the best model + vectorizer to  models/
    9. Saves plots (confusion matrix, accuracy comparison, class distribution)
"""

import os
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")                       # no GUI needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# ── allow importing from src/ ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "dataset.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

warnings.filterwarnings("ignore")          # suppress convergence warnings


# ──────────────────────────────────────────────────────────────────────────
# 1. Load & preprocess
# ──────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  LANGUAGE DETECTOR — TRAINING PIPELINE")
print("=" * 60)

print("\n📂  Loading dataset …")
df = pd.read_csv(DATA_PATH)
print(f"   Rows loaded: {len(df)}")
print(f"   Languages:   {df['Language'].unique().tolist()}")

print("\n🧹  Cleaning text …")
df["Text"] = df["Text"].apply(clean_text)

X = df["Text"]
y = df["Language"]

# ──────────────────────────────────────────────────────────────────────────
# 2. TF-IDF vectorization (character n-grams)
# ──────────────────────────────────────────────────────────────────────────
print("\n🔤  Building TF-IDF features (char n-grams 2–4) …")
vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
X_tfidf = vectorizer.fit_transform(X)
print(f"   Feature matrix shape: {X_tfidf.shape}")

# ──────────────────────────────────────────────────────────────────────────
# 3. Train / test split
# ──────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n📊  Split → Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# ──────────────────────────────────────────────────────────────────────────
# 4. Train & evaluate three models
# ──────────────────────────────────────────────────────────────────────────
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression":     LogisticRegression(max_iter=1000),
    "Linear SVM (LinearSVC)":  LinearSVC(max_iter=2000),
}

results = {}          # model_name → accuracy
best_name = None
best_acc  = 0.0
best_model = None

for name, model in models.items():
    print(f"\n{'─' * 60}")
    print(f"  Training: {name}")
    print(f"{'─' * 60}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print(f"\n  Accuracy: {acc:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred))

    if acc > best_acc:
        best_acc   = acc
        best_name  = name
        best_model = model

# ──────────────────────────────────────────────────────────────────────────
# 5. Save the best model + vectorizer
# ──────────────────────────────────────────────────────────────────────────
print(f"\n🏆  Best model: {best_name}  (accuracy {best_acc:.4f})")

model_path = os.path.join(MODEL_DIR, "language_model.pkl")
vec_path   = os.path.join(MODEL_DIR, "vectorizer.pkl")
joblib.dump(best_model, model_path)
joblib.dump(vectorizer, vec_path)
print(f"   Saved model      → {model_path}")
print(f"   Saved vectorizer  → {vec_path}")

# ──────────────────────────────────────────────────────────────────────────
# 6. Generate & save plots
# ──────────────────────────────────────────────────────────────────────────
labels = sorted(y.unique())

# --- 6a. Confusion matrix (best model) ---
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best, labels=labels)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
fig.savefig(cm_path, dpi=150)
plt.close(fig)
print(f"\n📈  Saved confusion matrix   → {cm_path}")

# --- 6b. Accuracy comparison bar chart ---
fig, ax = plt.subplots(figsize=(7, 4))
names = list(results.keys())
accs  = [results[n] for n in names]
bars  = ax.barh(names, accs, color=["#4c72b0", "#55a868", "#c44e52"])
ax.set_xlim(0, 1.05)
for bar, a in zip(bars, accs):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{a:.2%}", va="center", fontsize=11)
ax.set_xlabel("Accuracy")
ax.set_title("Model Accuracy Comparison")
plt.tight_layout()
acc_path = os.path.join(MODEL_DIR, "accuracy_comparison.png")
fig.savefig(acc_path, dpi=150)
plt.close(fig)
print(f"   Saved accuracy comparison → {acc_path}")

# --- 6c. Dataset class distribution ---
fig, ax = plt.subplots(figsize=(6, 4))
counts = df["Language"].value_counts()
counts.plot.bar(ax=ax, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
ax.set_ylabel("Number of Sentences")
ax.set_title("Dataset Distribution")
ax.set_xticklabels(counts.index, rotation=0)
plt.tight_layout()
dist_path = os.path.join(MODEL_DIR, "dataset_distribution.png")
fig.savefig(dist_path, dpi=150)
plt.close(fig)
print(f"   Saved distribution chart  → {dist_path}")

print("\n✅  Training complete!\n")
