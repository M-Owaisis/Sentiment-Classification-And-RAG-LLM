"""
Run LDA topic modeling experiments on the preprocessed Financial Phrase Bank data.
"""

from __future__ import annotations

import argparse
import json
import random
from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from gensim import corpora
from gensim.models import CoherenceModel, LdaModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "outputs" / "preprocessed_financial_phrasebank.csv"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "topic_modeling_summary.json"
DEFAULT_ASSIGNMENT_PATH = PROJECT_ROOT / "outputs" / "topic_assignments.csv"
DEFAULT_TOPIC_COUNTS = (5, 7, 10)
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class TopicResult:
    num_topics: int
    coherence: float
    keywords: Dict[int, List[str]]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at {csv_path}. Run data_prep_eda.py first.")
    df = pd.read_csv(csv_path)
    if "clean_tokens" not in df.columns:
        raise ValueError("Expected column 'clean_tokens' in preprocessed dataset.")
    if isinstance(df["clean_tokens"].iloc[0], str):
        df["clean_tokens"] = df["clean_tokens"].apply(literal_eval)
    return df


def build_corpus(tokens: Sequence[Sequence[str]]):
    dictionary = corpora.Dictionary(tokens)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(text) for text in tokens]
    return dictionary, corpus


def train_lda_models(
    corpus,
    dictionary,
    texts: Sequence[Sequence[str]],
    topic_counts: Sequence[int],
    passes: int,
    random_state: int,
) -> List[Tuple[LdaModel, TopicResult]]:
    results: List[Tuple[LdaModel, TopicResult]] = []
    for k in topic_counts:
        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            passes=passes,
            random_state=random_state,
            alpha="auto",
            eta="auto",
        )
        coherence_model = CoherenceModel(model=model, texts=texts, dictionary=dictionary, coherence="c_v")
        coherence_value = coherence_model.get_coherence()
        keywords = {
            topic_id: [word for word, _ in model.show_topic(topic_id, topn=10)]
            for topic_id in range(k)
        }
        results.append(
            (model, TopicResult(num_topics=k, coherence=coherence_value, keywords=keywords))
        )
    return results


def assign_topics(
    model: LdaModel,
    corpus,
    df: pd.DataFrame,
) -> pd.DataFrame:
    assignments = []
    for idx, (bow, row) in enumerate(zip(corpus, df.itertuples(index=False))):
        topic_distribution = model.get_document_topics(bow, minimum_probability=0.0)
        top_topic, top_prob = max(topic_distribution, key=lambda x: x[1])
        assignments.append(
            {
                "sentence_id": idx,
                "sentence": row.sentence,
                "label": row.label,
                "assigned_topic": top_topic,
                "topic_probability": round(top_prob, 4),
            }
        )
    return pd.DataFrame(assignments)


def infer_interpretations(keywords: Dict[int, List[str]]) -> Dict[int, str]:
    interpretations: Dict[int, str] = {}
    heuristics = [
        ({"profit", "revenue", "income", "earnings", "net"}, "company performance"),
        ({"market", "share", "stock", "trading", "exchange"}, "market activity"),
        ({"project", "plant", "construction", "capacity"}, "operations & expansion"),
        ({"loan", "debt", "financing", "capital"}, "financing & capital"),
        ({"acquisition", "merger", "buy", "sell"}, "m&a and transactions"),
        ({"regulation", "government", "policy"}, "regulation & policy"),
        ({"price", "cost", "expenses"}, "cost dynamics"),
    ]

    for topic_id, words in keywords.items():
        label = "general financial news"
        for trigger_set, desc in heuristics:
            if trigger_set.intersection(words):
                label = desc
                break
        interpretations[topic_id] = label
    return interpretations


def summarize_results(results: List[Tuple[LdaModel, TopicResult]]) -> Dict[str, object]:
    summary_payload = []
    for _, res in results:
        interpretations = infer_interpretations(res.keywords)
        summary_payload.append(
            {
                "num_topics": res.num_topics,
                "coherence": round(res.coherence, 4),
                "topics": [
                    {
                        "topic_id": topic_id,
                        "keywords": words,
                        "interpretation": interpretations[topic_id],
                    }
                    for topic_id, words in res.keywords.items()
                ],
            }
        )

    best_model_entry = max(summary_payload, key=lambda item: item["coherence"])
    summary = {
        "experiments": summary_payload,
        "best_model": best_model_entry,
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LDA topic modeling over financial text.")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--assignment-path", type=Path, default=DEFAULT_ASSIGNMENT_PATH)
    parser.add_argument(
        "--topic-counts",
        type=int,
        nargs="+",
        default=list(DEFAULT_TOPIC_COUNTS),
        help="List of topic counts to evaluate, e.g. --topic-counts 5 8 12",
    )
    parser.add_argument("--passes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    df = load_dataset(args.input_csv)
    tokens = df["clean_tokens"].tolist()
    dictionary, corpus = build_corpus(tokens)
    lda_results = train_lda_models(
        corpus=corpus,
        dictionary=dictionary,
        texts=tokens,
        topic_counts=args.topic_counts,
        passes=args.passes,
        random_state=args.seed,
    )
    summary = summarize_results(lda_results)

    best_num_topics = summary["best_model"]["num_topics"]
    best_model = next(model for model, res in lda_results if res.num_topics == best_num_topics)
    assignments = assign_topics(best_model, corpus, df)

    args.summary_path.parent.mkdir(parents=True, exist_ok=True)
    args.assignment_path.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    assignments.to_csv(args.assignment_path, index=False)

    print("Completed LDA experiments.")
    for entry in summary["experiments"]:
        print(f"Topics: {entry['num_topics']}\tCoherence: {entry['coherence']}")
    print(f"Best model uses {best_num_topics} topics.")
    print(f"Summary written to {args.summary_path}")
    print(f"Assignments written to {args.assignment_path}")


if __name__ == "__main__":
    main()

