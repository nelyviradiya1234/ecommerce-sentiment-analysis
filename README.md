# E-Commerce Review Sentiment & Aspect Analysis

Classifies product reviews as positive/neutral/negative, then goes a step
further with a lightweight **aspect-based sentiment layer** that pinpoints
*which specific aspect* (delivery, quality, price, packaging, customer
service) drove that sentiment — the difference between "this review is
negative" and "this review is negative because of packaging, even though
the customer liked the product quality."

## Business problem

A single sentiment score tells a business "customers are unhappy" but not
*why*. This project extracts what customers are actually complaining about
or praising per aspect, so a business can act on the specific problem
(e.g., a packaging supplier issue) instead of guessing from a dropping
average rating.

## Dataset

`data/ecommerce_reviews.csv` — 4,000 reviews across 5 product categories
(Electronics, Fashion, Home & Kitchen, Beauty & Personal Care, Mobile
Accessories), each with a star rating, overall sentiment label, and
per-aspect sentiment (from generation, used for validation).

This sandbox has no internet access, so a real review corpus (Kaggle Amazon/
Flipkart reviews, or NLTK's `movie_reviews` corpus) couldn't be downloaded.
`src/generate_data.py` instead builds reviews from a large pool of
hand-authored phrase fragments per aspect and sentiment, combined with
negation, intensifiers, and **mixed-sentiment reviews** (praising one
aspect while criticizing another) — the same kind of messy text a real
dataset contains, rather than clean templated positive/negative pairs.

**To use a real dataset:** download a Kaggle review dataset with
`[review_text, rating]` columns into `data/`; the TF-IDF + classifier
pipeline in `modeling.py` works unchanged (the aspect keyword lists may need
tuning to the new domain's vocabulary).

## Approach

1. **EDA** (`src/eda.py`) — sentiment/rating distributions, sentiment mix by
   category, review length by sentiment, top words per sentiment class,
   and aspect mention frequency.
2. **Text classification** (`src/modeling.py`) — TF-IDF (unigrams +
   bigrams, 5000 features) feeding Naive Bayes, Logistic Regression, and
   Linear SVM; compared on accuracy and **macro F1** (chosen over plain
   accuracy since the neutral class is a minority and accuracy alone would
   hide poor performance on it).
3. **Aspect-based sentiment extraction** — a keyword + local-context
   sentiment matcher that scans each sentence/clause for aspect keywords
   (delivery, quality, price, packaging, customer service) and classifies
   the sentiment of that specific mention. Deliberately rule-based (not a
   second ML model) so it's fully explainable and requires no additional
   training data — a real product would start here and only invest in a
   trained aspect model once labeled data exists.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | 88.9% | 0.654 |
| **Logistic Regression** | **92.2%** | **0.846** |
| Linear SVM | 89.7% | 0.689 |

Logistic Regression won clearly — Naive Bayes and SVM both struggled on the
minority **neutral** class (F1 of 0.09 and 0.18 respectively) while Logistic
Regression handled it far better (F1 0.63), which is why macro F1 (not
accuracy) was the model-selection metric.

The most predictive words per class make intuitive sense: *"overpriced,"
"flimsy," "disappointing"* → negative; *"premium," "highly recommend,"
"worth"* → positive — a good sanity check that the model learned real
signal, not noise.

**Aspect extraction demo** (from `modeling.py` output): a review saying
*"doesn't match the product photos, support never responded... price
doesn't justify the quality"* is correctly broken down as
`customer_service: negative`, while a separate review praising quality and
price but not mentioning delivery correctly omits delivery rather than
guessing.

## Project structure

```
sentiment_project/
├── data/
│   ├── ecommerce_reviews.csv        # generated review data
│   └── reviews_with_aspects.csv     # output: every review + detected aspects
├── src/
│   ├── generate_data.py             # synthetic review generator
│   ├── eda.py                       # exploratory analysis + figures
│   └── modeling.py                  # TF-IDF classifiers + aspect extractor
├── figures/                          # all 9 charts
├── models/
│   └── sentiment_model.pkl          # trained vectorizer + classifier
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/eda.py
python src/modeling.py
```

## Possible extensions

- Swap the keyword-based aspect extractor for a fine-tuned transformer
  (e.g. DistilBERT via `transformers`) once labeled aspect data is
  available — the keyword version is the honest MVP baseline to justify
  that investment.
- Deploy as a FastAPI endpoint (pairs with the resume-screener project's
  stack) that takes raw review text and returns overall + aspect sentiment.
- Build a Streamlit dashboard filterable by category/aspect, so a product
  team can monitor "packaging complaints this week" in real time.
