"""
app.py
Streamlit web app for sentiment analysis.
Supports both the baseline (TF-IDF) and fine-tuned DistilBERT model.
"""

import os
import joblib
import streamlit as st
import plotly.graph_objects as go

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="💬",
    layout="centered",
)

# ── Caching loaders ───────────────────────────────────────────────────────────
@st.cache_resource
def load_baseline():
    path = "models/baseline_model.pkl"
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_resource
def load_bert():
    try:
        from transformers import pipeline as hf_pipeline
        model_dir = "models/distilbert-sentiment"
        if not os.path.isdir(model_dir):
            return None
        return hf_pipeline(
            "text-classification",
            model=model_dir,
            tokenizer=model_dir,
            device=-1,          # CPU; change to 0 for GPU
        )
    except Exception:
        return None


# ── Helpers ───────────────────────────────────────────────────────────────────
def gauge_chart(prob: float, label: str):
    color = "#27AE60" if label == "Positive" else "#E74C3C"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 32}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color},
            "bgcolor": "white",
            "steps": [
                {"range": [0, 50], "color": "#FADBD8"},
                {"range": [50, 100], "color": "#D5F5E3"},
            ],
        },
        title={"text": f"Confidence — {label}", "font": {"size": 18}},
    ))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
    return fig


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("💬 Sentiment Analyzer")
st.caption("Amazon-review sentiment — Negative or Positive")

model_choice = st.radio(
    "Choose model",
    ["DistilBERT (fine-tuned)", "TF-IDF + Logistic Regression (baseline)"],
    horizontal=True,
)

review = st.text_area(
    "Paste a product review:",
    height=150,
    placeholder="e.g. The battery life is amazing and the screen looks gorgeous…",
)

analyze_btn = st.button("Analyze sentiment", type="primary", use_container_width=True)

if analyze_btn and review.strip():
    with st.spinner("Running inference…"):
        if model_choice.startswith("DistilBERT"):
            clf = load_bert()
            if clf is None:
                st.error("DistilBERT model not found. Run `python src/train_bert.py` first.")
                st.stop()
            result = clf(review[:512])[0]
            raw_label = result["label"]          # LABEL_0 / LABEL_1
            prob = result["score"]
            label = "Positive" if raw_label == "LABEL_1" else "Negative"
        else:
            clf = load_baseline()
            if clf is None:
                st.error("Baseline model not found. Run `python src/train_baseline.py` first.")
                st.stop()
            from src.preprocess import clean_text
            cleaned = clean_text(review)
            prob = clf.predict_proba([cleaned])[0][1]
            label = "Positive" if prob >= 0.5 else "Negative"
            if label == "Negative":
                prob = 1 - prob

    # ── Result ────────────────────────────────────────────────────────────────
    col1, col2 = st.columns([1, 2])
    with col1:
        emoji = "😊" if label == "Positive" else "😞"
        st.metric("Sentiment", f"{emoji} {label}")
    with col2:
        st.plotly_chart(gauge_chart(prob, label), use_container_width=True)

    with st.expander("Show cleaned text"):
        from src.preprocess import clean_text
        st.code(clean_text(review))

elif analyze_btn:
    st.warning("Please enter a review first.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with HuggingFace Transformers · scikit-learn · Streamlit")
