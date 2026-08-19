"""
generate_data.py
-----------------
Generates a realistic SYNTHETIC e-commerce product review dataset for an
Indian online retail context, with aspect-level sentiment signals baked in
(delivery, quality, price, packaging, customer service) — not just a
star rating.

This sandbox has no internet access, so a real review corpus (e.g. Kaggle's
"Amazon Reviews" or "Flipkart Product Reviews") couldn't be downloaded, and
neither could NLTK's movie_reviews corpus. Instead this generator builds
reviews from a large, hand-authored pool of realistic phrase fragments per
aspect and sentiment, combined with negation, intensifiers, and mixed-
sentiment reviews (praise one aspect, criticize another) — the same kind of
messy, real-world text a genuine review dataset would contain.

To use a REAL dataset instead: download a Kaggle review dataset into data/
with columns [review_text, rating] and skip this script; modeling.py's
TF-IDF + classifier pipeline works unchanged.
"""
import numpy as np
import pandas as pd

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

CATEGORIES = ["Electronics", "Fashion", "Home & Kitchen", "Beauty & Personal Care", "Mobile Accessories"]

PRODUCTS = {
    "Electronics": ["wireless earbuds", "bluetooth speaker", "smartwatch", "power bank", "laptop stand"],
    "Fashion": ["kurta set", "running shoes", "denim jacket", "handbag", "sunglasses"],
    "Home & Kitchen": ["non-stick pan", "mixer grinder", "bedsheet set", "storage containers", "table lamp"],
    "Beauty & Personal Care": ["face serum", "hair dryer", "lipstick set", "trimmer", "sunscreen"],
    "Mobile Accessories": ["phone case", "screen protector", "charging cable", "car mount", "memory card"],
}

ASPECTS = ["delivery", "quality", "price", "packaging", "customer_service"]

POS_PHRASES = {
    "delivery": ["arrived a day early", "delivery was super fast", "reached right on time",
                 "shipping was quicker than expected", "got it within 2 days"],
    "quality": ["build quality feels premium", "quality is genuinely impressive for the price",
                "material feels sturdy and well-made", "works exactly as described",
                "performance exceeded my expectations"],
    "price": ["great value for money", "worth every rupee", "surprisingly affordable for the quality",
              "best price I found anywhere", "reasonably priced compared to competitors"],
    "packaging": ["packaging was neat and secure", "came in solid protective packaging",
                  "well packed, no damage at all", "packaging felt premium"],
    "customer_service": ["support team resolved my issue quickly", "customer service was very helpful",
                          "got a prompt response when I had a question", "return process was hassle-free"],
}

NEG_PHRASES = {
    "delivery": ["delivery took way longer than promised", "shipment got delayed by a week",
                 "tracking info was completely wrong", "arrived very late", "delivery was a mess"],
    "quality": ["quality feels cheap and flimsy", "stopped working within days",
                "build quality is disappointing", "doesn't match the product photos",
                "feels like a knockoff, not the real thing"],
    "price": ["overpriced for what you get", "not worth the money at all",
              "found the same thing cheaper elsewhere", "price doesn't justify the quality"],
    "packaging": ["packaging was flimsy and torn", "arrived in a damaged box",
                  "no proper packaging, item was loose inside", "box was crushed on arrival"],
    "customer_service": ["support never responded to my emails", "customer service was rude and unhelpful",
                          "impossible to get a refund", "no one addressed my complaint"],
}

NEUTRAL_PHRASES = {
    "delivery": ["delivery was okay, nothing special", "arrived within the estimated window"],
    "quality": ["quality is average, does the job", "it's fine, not amazing but not bad either"],
    "price": ["price is about what I expected", "fairly priced, nothing to complain about"],
    "packaging": ["packaging was standard", "nothing special about the packaging"],
    "customer_service": ["haven't needed to contact support", "didn't interact with customer service"],
}

INTENSIFIERS_POS = ["Absolutely love it —", "Really happy with this —", "Pleasantly surprised —",
                     "Highly recommend —", "Very satisfied overall —", ""]
INTENSIFIERS_NEG = ["Quite disappointed —", "Really frustrated —", "Not happy at all —",
                     "Regret buying this —", "Would not recommend —", ""]

OPENERS = ["Bought this for daily use.", "Ordered this last month.", "Picked this up during a sale.",
           "Got this as a gift.", "Needed this urgently and ordered online.", ""]

CLOSERS_POS = ["Would definitely buy again.", "Recommending to friends and family.",
               "Five stars from me.", "Will be ordering more.", ""]
CLOSERS_NEG = ["Thinking of returning it.", "Won't be ordering from this brand again.",
               "Two stars, and that's being generous.", "Save your money.", ""]


def build_review(sentiment_bias, n_aspects=2):
    """sentiment_bias: 'positive', 'negative', or 'mixed'."""
    chosen_aspects = rng.choice(ASPECTS, size=n_aspects, replace=False)
    sentences = []
    aspect_sentiments = {}

    for aspect in chosen_aspects:
        if sentiment_bias == "positive":
            s = rng.choice(["pos"], p=[1.0])
        elif sentiment_bias == "negative":
            s = rng.choice(["neg"], p=[1.0])
        else:  # mixed
            s = rng.choice(["pos", "neg"], p=[0.5, 0.5])

        if s == "pos":
            phrase = rng.choice(POS_PHRASES[aspect])
        else:
            phrase = rng.choice(NEG_PHRASES[aspect])
        aspect_sentiments[aspect] = s
        sentences.append(phrase)

    opener = rng.choice(OPENERS)
    if sentiment_bias == "positive":
        intensifier = rng.choice(INTENSIFIERS_POS)
        closer = rng.choice(CLOSERS_POS)
    elif sentiment_bias == "negative":
        intensifier = rng.choice(INTENSIFIERS_NEG)
        closer = rng.choice(CLOSERS_NEG)
    else:
        intensifier = rng.choice(INTENSIFIERS_POS + INTENSIFIERS_NEG)
        closer = rng.choice(CLOSERS_POS + CLOSERS_NEG)

    body = f"{intensifier} " + ", ".join(sentences) + "."
    text = " ".join([p for p in [opener, body, closer] if p]).strip()
    return text, aspect_sentiments


def rating_from_sentiment(bias, aspect_sentiments):
    pos_count = sum(1 for v in aspect_sentiments.values() if v == "pos")
    neg_count = sum(1 for v in aspect_sentiments.values() if v == "neg")
    if bias == "positive":
        return int(rng.choice([4, 5], p=[0.35, 0.65]))
    if bias == "negative":
        return int(rng.choice([1, 2], p=[0.6, 0.4]))
    # mixed: rating depends on which aspects dominate, plus noise
    if pos_count > neg_count:
        return int(rng.choice([3, 4], p=[0.4, 0.6]))
    elif neg_count > pos_count:
        return int(rng.choice([2, 3], p=[0.6, 0.4]))
    else:
        return 3


def generate(n=4000):
    rows = []
    biases = rng.choice(["positive", "negative", "mixed"], size=n, p=[0.45, 0.35, 0.20])
    for i in range(n):
        bias = biases[i]
        n_aspects = int(rng.choice([1, 2, 3], p=[0.3, 0.5, 0.2]))
        text, aspect_sent = build_review(bias, n_aspects=n_aspects)
        rating = rating_from_sentiment(bias, aspect_sent)
        category = rng.choice(CATEGORIES)
        product = rng.choice(PRODUCTS[category])

        sentiment_label = "positive" if rating >= 4 else ("negative" if rating <= 2 else "neutral")

        row = {
            "review_id": f"REV-{100000+i}",
            "category": category,
            "product": product,
            "review_text": text,
            "rating": rating,
            "sentiment": sentiment_label,
        }
        for aspect in ASPECTS:
            row[f"aspect_{aspect}"] = aspect_sent.get(aspect, "not_mentioned")
        rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    import os
    df = generate()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ecommerce_reviews.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} reviews across {df.category.nunique()} categories")
    print(df.sentiment.value_counts(normalize=True).round(3))
    print(f"Saved to {out_path}")
