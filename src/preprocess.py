"""
preprocess.py
Text cleaning and dataset preparation utilities.
"""

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Clean a single review string."""
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)           # remove HTML tags
    text = re.sub(r"https?://\S+", " ", text)    # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)        # keep only letters
    text = re.sub(r"\s+", " ", text).strip()     # collapse whitespace
    tokens = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in STOP_WORDS and len(w) > 2
    ]
    return " ".join(tokens)


def load_and_prepare(csv_path: str, sample: int = None) -> pd.DataFrame:
    """
    Load Amazon reviews CSV, map star ratings to binary sentiment,
    and return a clean DataFrame with columns [text, label].

    Labels: 0 = negative (1-2 stars), 1 = positive (4-5 stars)
    3-star reviews are dropped (ambiguous).
    """
    df = pd.read_csv(csv_path)

    # Rename columns if needed (adjust to your dataset's actual column names)
    df = df.rename(columns={"reviewText": "text", "overall": "stars"})

    # Drop 3-star reviews
    df = df[df["stars"] != 3].copy()

    # Binary label
    df["label"] = (df["stars"] >= 4).astype(int)

    # Drop rows with missing text
    df = df.dropna(subset=["text"])

    if sample:
        df = df.sample(n=sample, random_state=42)

    df["clean_text"] = df["text"].apply(clean_text)

    return df[["text", "clean_text", "label"]].reset_index(drop=True)


if __name__ == "__main__":
    df = load_and_prepare("data/reviews.csv", sample=10000)
    print(df.head())
    print(f"\nDataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    df.to_csv("data/processed.csv", index=False)
    print("\nSaved to data/processed.csv")
