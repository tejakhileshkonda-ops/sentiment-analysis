"""
train_baseline.py
Train a TF-IDF + Logistic Regression baseline sentiment classifier.
Saves the trained pipeline to models/baseline_model.pkl
"""

import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from evaluate import print_report, plot_confusion_matrix

os.makedirs("models", exist_ok=True)


def train(csv_path: str = "data/processed.csv"):
    print("Loading data...")
    df = pd.read_csv(csv_path)

    X = df["clean_text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training TF-IDF + Logistic Regression pipeline...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50_000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            n_jobs=-1
        ))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print_report(y_test, y_pred, model_name="TF-IDF + Logistic Regression")
    plot_confusion_matrix(y_test, y_pred, save_path="models/baseline_cm.png")

    joblib.dump(pipeline, "models/baseline_model.pkl")
    print("\nModel saved to models/baseline_model.pkl")


if __name__ == "__main__":
    train()
