"""
FinBERT-based sentiment analysis with evaluation metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "outputs" / "preprocessed_financial_phrasebank.csv"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "outputs" / "finbert_metrics.json"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "finbert_predictions.csv"
MODEL_NAME = "ProsusAI/finbert"
SEED = 42
LABEL_ORDER = ["negative", "neutral", "positive"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset(csv_path: Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at {csv_path}. Run preprocessing first.")
    df = pd.read_csv(csv_path)
    required_columns = {"sentence", "label"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df


class FinBertSentimentAnalyzer:
    def __init__(self, model_name: str = MODEL_NAME, max_length: int = 256):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.max_length = max_length
        self.id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}

    def predict(self, sentences: List[str], batch_size: int = 16) -> Dict[str, List]:
        predictions: List[str] = []
        probabilities: List[float] = []

        self.model.eval()
        total_batches = math.ceil(len(sentences) / batch_size)
        print(f"Starting inference on {len(sentences)} sentences ({total_batches} batches)...")

        with torch.no_grad():
            for batch_idx in range(total_batches):
                batch_texts = sentences[batch_idx * batch_size : (batch_idx + 1) * batch_size]
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                confs, pred_ids = torch.max(probs, dim=-1)

                predictions.extend([self.id2label[pred_id.item()] for pred_id in pred_ids])
                probabilities.extend([conf.item() for conf in confs])
                print(f"[FinBERT] Processed batch {batch_idx + 1}/{total_batches}")

        print("Inference complete.")
        return {"labels": predictions, "confidences": probabilities}


def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, object]:
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_ORDER, zero_division=0
    )
    report = classification_report(
        y_true, y_pred, labels=LABEL_ORDER, target_names=LABEL_ORDER, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    metrics = {
        "accuracy": round(accuracy, 4),
        "precision": {label: round(score, 4) for label, score in zip(LABEL_ORDER, precision)},
        "recall": {label: round(score, 4) for label, score in zip(LABEL_ORDER, recall)},
        "f1": {label: round(score, 4) for label, score in zip(LABEL_ORDER, f1)},
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FinBERT sentiment analysis on financial text.")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    df = load_dataset(args.input_csv)
    analyzer = FinBertSentimentAnalyzer(max_length=args.max_length)
    predictions = analyzer.predict(df["sentence"].tolist(), batch_size=args.batch_size)

    metrics = compute_metrics(df["label"].tolist(), predictions["labels"])
    output_df = pd.DataFrame(
        {
            "sentence": df["sentence"],
            "true_label": df["label"],
            "predicted_label": predictions["labels"],
            "confidence": predictions["confidences"],
        }
    )

    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    output_df.to_csv(args.predictions_path, index=False)

    print(f"FinBERT evaluation complete. Accuracy: {metrics['accuracy']}")
    print(f"Metrics saved to {args.metrics_path}")
    print(f"Predictions saved to {args.predictions_path}")


if __name__ == "__main__":
    main()

