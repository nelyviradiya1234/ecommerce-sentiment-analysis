"""
modeling.py — TF-IDF + classical ML sentiment classification, plus a
keyword-based aspect-sentiment extractor (delivery/quality/price/packaging/
customer_service) applied to any new review text — the "beyond basic
classification" layer that makes this project useful for a real business:
not just "is this review positive," but "what specifically did the
customer like or dislike."
"""
import os
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.calibration import CalibratedClassifierCV

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
FIG = os.path.join(BASE, "figures") + os.sep
MODELS = os.path.join(BASE, "models") + os.sep
os.makedirs(FIG, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, "ecommerce_reviews.csv"))

X = df["review_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, stop_words="english")
X_train_tf = tfidf.fit_transform(X_train)
X_test_tf = tfidf.transform(X_test)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Linear SVM": CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000)),
}

results = {}
fitted = {}
for name, clf in models.items():
    clf.fit(X_train_tf, y_train)
    preds = clf.predict(X_test_tf)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    results[name] = {"acc": acc, "f1": f1, "preds": preds}
    fitted[name] = clf
    print(f"{name:22s} | Accuracy: {acc:.3f} | Macro F1: {f1:.3f}")
    print(classification_report(y_test, preds))
    print("-" * 60)

best_name = max(results, key=lambda k: results[k]["f1"])
best_clf = fitted[best_name]
print(f"\nBest model: {best_name}")

joblib.dump({"vectorizer": tfidf, "model": best_clf}, MODELS + "sentiment_model.pkl")

# ---------------------------------------------------------------- Confusion matrix
cm = confusion_matrix(y_test, results[best_name]["preds"], labels=["negative", "neutral", "positive"])
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["negative", "neutral", "positive"],
            yticklabels=["negative", "neutral", "positive"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG + "07_confusion_matrix.png")
plt.close()

# ---------------------------------------------------------------- Model comparison
fig, ax = plt.subplots(figsize=(6.5, 4.5))
names = list(results.keys())
f1s = [results[n]["f1"] for n in names]
ax.bar(names, f1s, color="#2A6F97")
for i, v in enumerate(f1s):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")
ax.set_ylabel("Macro F1 score")
ax.set_title("Model Comparison — Sentiment Classification", fontsize=13, fontweight="bold")
ax.set_ylim(0, 1)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(FIG + "08_model_comparison.png")
plt.close()

# ---------------------------------------------------------------- Most predictive words (Logistic Regression)
if "Logistic Regression" in fitted:
    lr = fitted["Logistic Regression"]
    feature_names = np.array(tfidf.get_feature_names_out())
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, cls in zip(axes, lr.classes_):
        idx = list(lr.classes_).index(cls)
        coefs = lr.coef_[idx]
        top_idx = np.argsort(coefs)[-12:]
        ax.barh(feature_names[top_idx], coefs[top_idx], color="#2A6F97")
        ax.set_title(f'Top words → "{cls}"', fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG + "09_predictive_words.png")
    plt.close()

# ---------------------------------------------------------------- Aspect-based sentiment extractor
# Keyword-based (not ML) — a lightweight, explainable layer that answers
# "what specifically drove this rating" for any new review text.
ASPECT_KEYWORDS = {
    "delivery": ["delivery", "shipping", "shipment", "arrived", "arrive", "tracking"],
    "quality": ["quality", "build", "material", "performance", "durable", "sturdy"],
    "price": ["price", "money", "worth", "value", "expensive", "afford", "rupee", "cheap"],
    "packaging": ["packaging", "package", "box", "packed"],
    "customer_service": ["support", "service", "refund", "return", "response", "complaint"],
}
NEG_WORDS = {"not", "no", "never", "disappointed", "disappointing", "poor", "bad", "worst",
             "flimsy", "cheap", "damaged", "delayed", "late", "rude", "unhelpful", "torn",
             "crushed", "wrong", "regret", "overpriced", "impossible"}
POS_WORDS = {"great", "good", "excellent", "premium", "fast", "quick", "happy", "love",
             "recommend", "worth", "impressive", "sturdy", "neat", "secure", "helpful",
             "affordable", "reasonable", "surprised", "satisfied"}


def extract_aspect_sentiment(text):
    text_lower = text.lower()
    sentences = re.split(r"[.,;]", text_lower)
    findings = {}
    for aspect, keywords in ASPECT_KEYWORDS.items():
        for sent in sentences:
            if any(kw in sent for kw in keywords):
                pos_hits = sum(1 for w in POS_WORDS if w in sent)
                neg_hits = sum(1 for w in NEG_WORDS if w in sent)
                if neg_hits > pos_hits:
                    findings[aspect] = "negative"
                elif pos_hits > neg_hits:
                    findings[aspect] = "positive"
                else:
                    findings[aspect] = "mentioned (neutral)"
                break
    return findings


# Demo on a few test reviews
print("\n--- Aspect-based sentiment demo (3 sample reviews) ---")
for sample_text in X_test.sample(3, random_state=1):
    print(f"\nReview: {sample_text}")
    print(f"Aspects detected: {extract_aspect_sentiment(sample_text)}")

# Save aspect extraction function's output for the whole test set (business-facing artifact)
aspect_results = []
for text in df["review_text"]:
    found = extract_aspect_sentiment(text)
    aspect_results.append(found)
df["detected_aspects"] = aspect_results
df.to_csv(os.path.join(DATA, "reviews_with_aspects.csv"), index=False)
print("\nSaved reviews_with_aspects.csv with per-review aspect breakdown")
