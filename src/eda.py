"""
eda.py — Exploratory analysis for the E-Commerce Review Sentiment project.
"""
import os
import re
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
FIG = os.path.join(BASE, "figures") + os.sep
os.makedirs(FIG, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, "ecommerce_reviews.csv"))
print(df.shape)
print(df.sentiment.value_counts())

PALETTE = {"positive": "#2E7D32", "negative": "#E4572E", "neutral": "#8D8D8D"}

# 1. Sentiment distribution
fig, ax = plt.subplots(figsize=(6, 4.5))
counts = df.sentiment.value_counts()
ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index])
for i, v in enumerate(counts.values):
    ax.text(i, v + 20, f"{v:,}\n({v/len(df):.1%})", ha="center", fontweight="bold")
ax.set_title("Review Sentiment Distribution", fontsize=13, fontweight="bold")
ax.set_ylabel("Number of reviews")
plt.tight_layout()
plt.savefig(FIG + "01_sentiment_distribution.png")
plt.close()

# 2. Rating distribution
fig, ax = plt.subplots(figsize=(6, 4.5))
rating_counts = df.rating.value_counts().sort_index()
ax.bar(rating_counts.index.astype(str), rating_counts.values, color="#2A6F97")
ax.set_title("Star Rating Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Rating")
ax.set_ylabel("Number of reviews")
plt.tight_layout()
plt.savefig(FIG + "02_rating_distribution.png")
plt.close()

# 3. Sentiment by category
fig, ax = plt.subplots(figsize=(9, 5))
ct = pd.crosstab(df.category, df.sentiment, normalize="index")[["positive", "neutral", "negative"]]
ct.plot(kind="barh", stacked=True, ax=ax, color=[PALETTE["positive"], PALETTE["neutral"], PALETTE["negative"]])
ax.set_title("Sentiment Mix by Product Category", fontsize=13, fontweight="bold")
ax.set_xlabel("Share of reviews")
ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(FIG + "03_sentiment_by_category.png")
plt.close()

# 4. Review length by sentiment
df["review_length"] = df.review_text.str.split().apply(len)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
sns.boxplot(data=df, x="sentiment", y="review_length", hue="sentiment",
            palette=PALETTE, ax=ax, legend=False, order=["negative", "neutral", "positive"])
ax.set_title("Review Length by Sentiment", fontsize=13, fontweight="bold")
ax.set_ylabel("Word count")
plt.tight_layout()
plt.savefig(FIG + "04_review_length.png")
plt.close()

# 5. Top words per sentiment (simple frequency, stopwords removed)
STOPWORDS = set("""a an the this that it is was were are be been being to of for and or but
in on at with as by from up down out over under again then once i me my we our you your
he she they them his her its it's got get this that s""".split())


def top_words(texts, n=15):
    words = []
    for t in texts:
        tokens = re.findall(r"[a-zA-Z']+", t.lower())
        words.extend([w for w in tokens if w not in STOPWORDS and len(w) > 2])
    return Counter(words).most_common(n)


fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, sentiment, color in zip(axes, ["positive", "negative"], [PALETTE["positive"], PALETTE["negative"]]):
    tw = top_words(df[df.sentiment == sentiment].review_text, n=15)
    words, counts_ = zip(*tw)
    ax.barh(words[::-1], counts_[::-1], color=color)
    ax.set_title(f"Top Words — {sentiment.capitalize()} Reviews", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG + "05_top_words_by_sentiment.png")
plt.close()

# 6. Aspect mention frequency and sentiment split
aspect_cols = [c for c in df.columns if c.startswith("aspect_")]
aspect_data = []
for col in aspect_cols:
    aspect_name = col.replace("aspect_", "")
    vc = df[col].value_counts()
    aspect_data.append({
        "aspect": aspect_name,
        "positive": vc.get("pos", 0),
        "negative": vc.get("neg", 0),
        "mentioned": vc.get("pos", 0) + vc.get("neg", 0),
    })
aspect_df = pd.DataFrame(aspect_data).sort_values("mentioned", ascending=False)

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(aspect_df))
width = 0.35
ax.bar(x - width/2, aspect_df["positive"], width, label="Positive mentions", color=PALETTE["positive"])
ax.bar(x + width/2, aspect_df["negative"], width, label="Negative mentions", color=PALETTE["negative"])
ax.set_xticks(x)
ax.set_xticklabels(aspect_df["aspect"], rotation=20, ha="right")
ax.set_title("Aspect-Level Sentiment: What Do Customers Talk About?", fontsize=13, fontweight="bold")
ax.set_ylabel("Number of mentions")
ax.legend()
plt.tight_layout()
plt.savefig(FIG + "06_aspect_sentiment.png")
plt.close()

print("EDA figures saved to figures/")
print("\nAspect mention summary:")
print(aspect_df.to_string(index=False))
