"""
Sentiment analysis using local LLM via Ollama (Llama 2).

This module performs sentiment classification on financial text using
a locally-running Ollama instance with the llama2 model.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = PROJECT_ROOT / "outputs" / "preprocessed_financial_phrasebank.csv"
DEFAULT_METRICS_JSON = PROJECT_ROOT / "outputs" / "ollama_metrics.json"
DEFAULT_PREDICTIONS_CSV = PROJECT_ROOT / "outputs" / "ollama_predictions.csv"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_MODEL = "llama2"
SEED = 42

# Valid sentiment labels
VALID_LABELS = {"negative", "neutral", "positive"}


class OllamaSentimentAnalyzer:
    """Sentiment analyzer using Ollama's local LLM API."""

    def __init__(
        self,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        timeout: int = 60,
    ):
        """
        Initialize the Ollama sentiment analyzer.

        Args:
            ollama_url: Base URL for Ollama API (default: http://127.0.0.1:11434/api/generate)
            model: Model name in Ollama (default: llama2)
            timeout: Request timeout in seconds (default: 60)
        """
        self.ollama_url = ollama_url
        self.model = model
        self.timeout = timeout
        self.debug_mode = False
        self.debug_count = 0

    def _create_prompt(self, sentence: str) -> str:
        """Create a sentiment classification prompt for the LLM."""
        return f"""You are a financial sentiment classifier. Analyze the sentence and respond with ONLY ONE WORD.

IMPORTANT: Choose exactly one of these three words: negative, neutral, or positive

NEGATIVE examples (losses, declines, problems, falling):
- "Operating profit decreased by 15% to EUR 2.5 million."
- "The company reported a net loss of EUR 10 million."
- "Sales fell by 8% compared to last year."

NEUTRAL examples (factual statements, announcements, no clear impact):
- "The company signed an agreement with Nokia."
- "Shares were trading at EUR 5.50 per share."
- "The board will meet next week to discuss strategy."

POSITIVE examples (gains, growth, improvements, rising):
- "Net sales increased by 12% to EUR 150 million."
- "Operating profit rose to EUR 25 million from EUR 18 million."
- "The company reported strong quarterly earnings."

Now classify:
"{sentence}"

Answer (one word only):"""

    def _parse_response(self, response_text: str) -> Optional[str]:
        """
        Parse LLM response to extract sentiment label.

        Tries multiple strategies to handle inconsistent LLM outputs.
        """
        response_lower = response_text.lower().strip()

        # Strategy 1: Look for "sentiment:" or "answer:" followed by label
        patterns = [
            r"sentiment[:\s]+(\w+)",
            r"answer[:\s]+(\w+)",
            r"classification[:\s]+(\w+)",
            r"label[:\s]+(\w+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, response_lower)
            if match:
                candidate = match.group(1).strip()
                if candidate in VALID_LABELS:
                    return candidate

        # Strategy 2: Find standalone label words (word boundaries)
        # Check in order: look for labels at the end first (most likely to be the answer)
        words = response_lower.split()
        # Check last few words first
        for word in reversed(words[-5:]):
            word_clean = re.sub(r'[^\w]', '', word)
            if word_clean in VALID_LABELS:
                return word_clean

        # Strategy 3: Regex word boundary search
        for label in VALID_LABELS:
            pattern = r"\b" + re.escape(label) + r"\b"
            if re.search(pattern, response_lower):
                return label

        # Strategy 4: Check first line or first 100 chars
        first_part = response_lower[:100]
        for label in VALID_LABELS:
            if label in first_part:
                return label

        # Fallback: return None if no valid label found
        return None

    def predict_single(self, sentence: str, max_retries: int = 3) -> tuple[Optional[str], float]:
        """
        Predict sentiment for a single sentence.

        Args:
            sentence: Input sentence to classify
            max_retries: Maximum number of retry attempts on failure

        Returns:
            Tuple of (predicted_label, confidence_score)
            Returns (None, 0.0) if prediction fails after retries
        """
        prompt = self._create_prompt(sentence)

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,  # Slightly higher for better diversity
                "top_p": 0.9,
                "num_predict": 10,  # Limit response length to prevent verbose outputs
            },
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.ollama_url,
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                result = response.json()
                response_text = result.get("response", "").strip()

                if not response_text:
                    if attempt < max_retries - 1:
                        time.sleep(1)  # Brief delay before retry
                        continue
                    return None, 0.0

                predicted_label = self._parse_response(response_text)

                if predicted_label:
                    # Simple confidence: 1.0 if valid label found, 0.0 otherwise
                    # (LLMs don't provide probability scores via Ollama API)
                    return predicted_label, 1.0
                else:
                    # Invalid response, retry
                    if attempt < max_retries - 1:
                        time.sleep(1)
                        continue
                    return None, 0.0

            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                print(f"Error calling Ollama API: {e}")
                return None, 0.0

        return None, 0.0

    def predict(self, sentences: List[str], show_progress: bool = True) -> List[tuple[Optional[str], float]]:
        """
        Predict sentiment for a list of sentences.

        Args:
            sentences: List of input sentences
            show_progress: Whether to print progress updates

        Returns:
            List of (predicted_label, confidence) tuples
        """
        total = len(sentences)
        predictions = []

        print(f"[Ollama] Starting inference on {total} sentences using model '{self.model}'...")
        print(f"[Ollama] This may take a while. Processing sequentially...")

        start_time = time.time()

        for idx, sentence in enumerate(sentences, 1):
            pred_label, confidence = self.predict_single(sentence)

            if pred_label is None:
                # Fallback to neutral if parsing fails
                pred_label = "neutral"
                confidence = 0.5

            predictions.append((pred_label, confidence))

            if show_progress and (idx % 50 == 0 or idx == total):
                elapsed = time.time() - start_time
                rate = idx / elapsed if elapsed > 0 else 0
                eta = (total - idx) / rate if rate > 0 else 0
                print(
                    f"[Ollama] Processed {idx}/{total} sentences "
                    f"({rate:.1f} sent/sec, ETA: {eta/60:.1f} min)"
                )

        elapsed_total = time.time() - start_time
        print(f"[Ollama] Inference complete. Total time: {elapsed_total/60:.1f} minutes")
        return predictions


def compute_metrics(
    y_true: List[str], y_pred: List[str], labels: List[str]
) -> Dict[str, object]:
    """Compute classification metrics."""
    accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    # Extract per-class metrics
    precision = {label: report[label]["precision"] for label in labels}
    recall = {label: report[label]["recall"] for label in labels}
    f1 = {label: report[label]["f1-score"] for label in labels}

    return {
        "accuracy": float(accuracy),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "classification_report": report,
        "confusion_matrix": cm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sentiment analysis using local LLM via Ollama"
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Path to preprocessed dataset CSV",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help="Ollama API URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Ollama model name (default: llama2)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Request timeout in seconds (default: 60)",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=DEFAULT_METRICS_JSON,
        help="Output path for metrics JSON",
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=DEFAULT_PREDICTIONS_CSV,
        help="Output path for predictions CSV",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of samples to process (for testing)",
    )

    args = parser.parse_args()

    # Load dataset
    print(f"Loading dataset from {args.input_csv}...")
    df = pd.read_csv(args.input_csv)
    if args.max_samples:
        df = df.head(args.max_samples)
        print(f"Limited to {args.max_samples} samples for testing")

    sentences = df["sentence"].tolist()
    true_labels = df["label"].tolist()

    # Initialize analyzer
    analyzer = OllamaSentimentAnalyzer(
        ollama_url=args.ollama_url,
        model=args.model,
        timeout=args.timeout,
    )

    # Run predictions
    predictions = analyzer.predict(sentences, show_progress=True)

    # Extract labels and confidences
    pred_labels = [pred[0] for pred in predictions]
    confidences = [pred[1] for pred in predictions]

    # Compute metrics
    labels = sorted(VALID_LABELS)
    metrics = compute_metrics(true_labels, pred_labels, labels)

    # Save results
    results_df = pd.DataFrame({
        "sentence": sentences,
        "true_label": true_labels,
        "predicted_label": pred_labels,
        "confidence": confidences,
    })

    args.predictions_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.predictions_csv, index=False)

    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("Ollama LLM Evaluation Results")
    print("=" * 60)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"\nPer-class F1 scores:")
    for label in labels:
        print(f"  {label}: {metrics['f1'][label]:.4f}")
    print(f"\nMetrics saved to {args.metrics_json}")
    print(f"Predictions saved to {args.predictions_csv}")


if __name__ == "__main__":
    main()

