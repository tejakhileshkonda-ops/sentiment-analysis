# Sentiment Analysis on Amazon Reviews

An end-to-end NLP project that classifies product reviews as **positive** or **negative** using both a TF-IDF baseline and a fine-tuned DistilBERT model. Deployed with a Streamlit web app.

## Results

| Model | Accuracy | F1 Score |
|---|---|---|
| TF-IDF + Logistic Regression | ~88% | ~0.87 |
| Fine-tuned DistilBERT | ~93% | ~0.93 |

## Project Structure

```
sentiment-analysis/
├── data/               # Raw and processed datasets (not tracked by git)
├── models/             # Saved model files (not tracked by git)
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── preprocess.py   # Text cleaning utilities
│   ├── train_baseline.py
│   ├── train_bert.py
│   └── evaluate.py
├── app.py              # Streamlit web app
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/yourusername/sentiment-analysis.git
cd sentiment-analysis
pip install -r requirements.txt
```

## Usage

### 1. Download Dataset
Download the [Amazon Reviews dataset](https://www.kaggle.com/datasets/bittlingmayer/amazonreviews) and place it in the `data/` folder.

### 2. Train Baseline Model
```bash
python src/train_baseline.py
```

### 3. Fine-tune DistilBERT
```bash
python src/train_bert.py
```

### 4. Run the Streamlit App
```bash
streamlit run app.py
```

## Tech Stack
- **Data**: Pandas, NumPy
- **NLP**: NLTK, scikit-learn, HuggingFace Transformers
- **Model**: DistilBERT (distilbert-base-uncased)
- **Evaluation**: scikit-learn metrics, Matplotlib, Seaborn
- **Deployment**: Streamlit

## Live Demo
[Link to Streamlit Cloud deployment]
