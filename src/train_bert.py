"""
train_bert.py
Fine-tune DistilBERT for binary sentiment classification.
Saves the model to models/distilbert-sentiment/
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

# FIX 1: Prevent Python from confusing the local 'src/evaluate.py' 
# with the official Hugging Face 'evaluate' library.
if "src" in sys.path[0] or "." in sys.path[0]:
    sys.path.pop(0)

import evaluate as hf_evaluate

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "models/distilbert-sentiment"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load evaluation tools
accuracy_metric = hf_evaluate.load("accuracy")
f1_metric = hf_evaluate.load("f1")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=predictions, references=labels)
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="binary")
    return {**acc, **f1}


def tokenize_fn(batch, tokenizer):
    return tokenizer(batch["text"], truncation=True, max_length=256)


def train(csv_path: str = "data/processed.csv"):
    print("Loading data...")
    df = pd.read_csv(csv_path)[["clean_text", "label"]]
    df = df.rename(columns={"clean_text": "text"})

    train_df, eval_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df["label"])

    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    eval_dataset = Dataset.from_pandas(eval_df.reset_index(drop=True))

    print(f"Train size: {len(train_dataset)} | Eval size: {len(eval_dataset)}")

    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = train_dataset.map(
        lambda b: tokenize_fn(b, tokenizer), batched=True, remove_columns=["text"]
    )
    eval_dataset = eval_dataset.map(
        lambda b: tokenize_fn(b, tokenizer), batched=True, remove_columns=["text"]
    )

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    # Check if a GPU is available to safely toggle fp16 stability acceleration
    import torch
    use_fp16 = torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        warmup_steps=500,
        weight_decay=0.01,
        learning_rate=2e-5,
        eval_strategy="epoch",  
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        fp16=use_fp16,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,  # <-- FIX 2: Changed from tokenizer=tokenizer for v4.40+
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("Starting fine-tuning...")
    trainer.train()

    print(f"\nSaving best model to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done!")


if __name__ == "__main__":
    train()