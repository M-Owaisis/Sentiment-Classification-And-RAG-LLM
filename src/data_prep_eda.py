"""
Utilities for loading the Financial Phrase Bank dataset, cleaning text, and
producing basic exploratory analytics.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = (
    PROJECT_ROOT / "dataset" / "FinancialPhraseBank-v1.0" / "Sentences_66Agree.txt"
)
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "dataset_profile.json"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "outputs" / "preprocessed_financial_phrasebank.csv"
SEED = 42

TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
STOPWORDS = set(ENGLISH_STOP_WORDS)


def set_seed(seed: int = SEED) -> None:
    """Ensure deterministic behavior across numpy, random, and pandas sampling."""
    random.seed(seed)
    np.random.seed(seed)


def load_phrasebank(file_path: Path) -> pd.DataFrame:
    """
    Load the Financial Phrase Bank dataset.

    The dataset uses "sentence@sentiment" format per line.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    records: List[Dict[str, str]] = []
    def _stream_lines():
        try:
            with file_path.open("r", encoding="utf-8") as handle:
                yield from handle
        except UnicodeDecodeError:
            with file_path.open("r", encoding="latin-1") as handle:
                yield from handle

    for raw_line in _stream_lines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            sentence, label = line.rsplit("@", maxsplit=1)
        except ValueError as exc:
            raise ValueError(f"Malformed line: {line}") from exc
        records.append({"sentence": sentence.strip(), "label": label.strip().lower()})

    df = pd.DataFrame(records)
    valid_labels = {"positive", "neutral", "negative"}
    unexpected = set(df["label"].unique()) - valid_labels
    if unexpected:
        raise ValueError(f"Unexpected sentiment labels found: {unexpected}")
    return df


def normalize_text(text: str) -> List[str]:
    """Lowercase, strip punctuation, and remove stopwords."""
    lowered = text.lower()
    tokens = TOKEN_PATTERN.findall(lowered)
    filtered_tokens = [token for token in tokens if token not in STOPWORDS]
    return filtered_tokens


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Generate cleaned tokens, cleaned text, and token counts."""
    df = df.copy()
    df["clean_tokens"] = df["sentence"].apply(normalize_text)
    df["clean_text"] = df["clean_tokens"].apply(lambda tokens: " ".join(tokens))
    df["token_length"] = df["clean_tokens"].apply(len)
    df["char_length"] = df["sentence"].apply(len)
    return df


def dataset_insights(df: pd.DataFrame) -> Dict[str, object]:
    """Compute class balance, descriptive statistics, and sample sentences."""
    label_counts = df["label"].value_counts().sort_index()
    label_distribution = (
        label_counts / label_counts.sum()
    ).round(4)  # retain precision while remaining readable

    samples: Dict[str, List[str]] = {}
    for label, subset in df.groupby("label"):
        sample_size = min(3, len(subset))
        samples[label] = subset["sentence"].sample(sample_size, random_state=SEED).tolist()

    token_stats = df["token_length"].describe(percentiles=[0.25, 0.5, 0.75]).to_dict()
    char_stats = df["char_length"].describe(percentiles=[0.25, 0.5, 0.75]).to_dict()

    insight_payload = {
        "dataset_size": len(df),
        "label_counts": label_counts.to_dict(),
        "label_distribution": label_distribution.to_dict(),
        "token_length_stats": {k: float(v) for k, v in token_stats.items()},
        "char_length_stats": {k: float(v) for k, v in char_stats.items()},
        "sample_sentences": samples,
        "vocabulary_size": int(len(Counter(token for tokens in df["clean_tokens"] for token in tokens))),
    }
    return insight_payload


def persist_outputs(df: pd.DataFrame, insights: Dict[str, object], report_path: Path, csv_path: Path) -> None:
    """Write cleaned dataset and EDA report to disk."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(csv_path, index=False)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(insights, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Data preprocessing & EDA for Financial Phrase Bank.")
    parser.add_argument(
        "--input-file",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the Financial Phrase Bank file (sentence@label format).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Where to store the JSON EDA report.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Where to store the cleaned dataset.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    df = load_phrasebank(args.input_file)
    processed_df = preprocess_dataframe(df)
    insights = dataset_insights(processed_df)
    persist_outputs(processed_df, insights, args.report_path, args.output_csv)

    print(f"Loaded {insights['dataset_size']} rows from {args.input_file.name}")
    print("Label counts:", insights["label_counts"])
    print("Token length (mean/median):", insights["token_length_stats"]["mean"], "/", insights["token_length_stats"]["50%"])
    print(f"Wrote cleaned data to {args.output_csv}")
    print(f"Wrote EDA report to {args.report_path}")


if __name__ == "__main__":
    main()

