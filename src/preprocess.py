"""
preprocess.py
Text cleaning and dataset preparation utilities.
"""

import sys
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Automatically handle local module paths
sys.path.append(".")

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
    Loads parsed Amazon reviews, cleans the text column directly,
    and returns a clean DataFrame with columns [clean_text, label].
    """
    df = pd.read_csv(csv_path)

    # Handle scenario if data columns came from parse_data.py
    if "clean_text" in df.columns and "text" not in df.columns:
        df = df.rename(columns={"clean_text": "text"})

    # Drop rows with missing text
    df = df.dropna(subset=["text"])

    if sample and len(df) > sample:
        df = df.sample(n=sample, random_state=42)

    # Run NLP text cleaning pipeline
    df["clean_text"] = df["text"].apply(clean_text)

    # Drop empty records post-cleaning
    df = df[df["clean_text"].str.strip() != ""]

    return df[["text", "clean_text", "label"]].reset_index(drop=True)


if __name__ == "__main__":
    # Use the sample file generated from parse_data.py
    df = load_and_prepare("data/reviews.csv", sample=10000)
    print(df.head())
    print(f"\nDataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    
    # Save the polished output file
    df.to_csv("data/processed.csv", index=False)
    print("\nSaved to data/processed.csv")