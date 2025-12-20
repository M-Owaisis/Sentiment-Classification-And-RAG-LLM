"""
RAG-Enhanced Sentiment Analysis using Groq (Llama 3.3 70B Versatile).

Pipeline overview:
1. Load dataset, optionally subsample, and stratified train/test split
2. Build/cached SentenceTransformer embeddings + FAISS index on train split only
3. Retrieve top-k train sentences for each test query (labels hidden from prompt)
4. Send Groq chat completion request to classify sentiment with RAG context
5. Evaluate predictions on the held-out test set and save metrics/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = PROJECT_ROOT / "outputs" / "preprocessed_financial_phrasebank.csv"
DEFAULT_METRICS_JSON = PROJECT_ROOT / "outputs" / "rag_groq_metrics.json"
DEFAULT_PREDICTIONS_CSV = PROJECT_ROOT / "outputs" / "rag_groq_predictions.csv"
DEFAULT_EMBEDDINGS_DIR = PROJECT_ROOT / "outputs" / "embeddings_cache"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_API_KEY = "dummy_key_remove_before_push"
DEFAULT_MAX_SAMPLES = 300
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_SEED = 42
DEFAULT_REQUEST_INTERVAL = 4.0  # seconds between Groq calls (safer than 2.2)
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
VALID_LABELS = {"negative", "neutral", "positive"}


class RAGGroqSentimentAnalyzer:
    """RAG sentiment analyzer powered by Groq's Llama models."""

    def __init__(
        self,
        api_key: str,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        top_k: int = 5,
        groq_model: str = DEFAULT_GROQ_MODEL,
        embeddings_cache_dir: Optional[Path] = None,
        request_interval: float = DEFAULT_REQUEST_INTERVAL,
    ) -> None:
        self.api_key = api_key
        self.top_k = top_k
        self.embedding_model_name = embedding_model
        self.embeddings_cache_dir = embeddings_cache_dir or DEFAULT_EMBEDDINGS_DIR
        self.groq_model = groq_model
        self.request_interval = request_interval

        print(f"Loading embedding model: {embedding_model}...")
        self.embedding_model = SentenceTransformer(embedding_model)
        print("Embedding model loaded.")

        self.index: Optional[faiss.IndexFlatL2] = None
        self.corpus_sentences: Optional[List[str]] = None
        self.corpus_labels: Optional[List[str]] = None

    # --------------------- Embedding cache helpers --------------------- #
    def _cache_paths(self, sentences: List[str]) -> Tuple[Path, Path]:
        corpus_hash = hashlib.md5("".join(sentences).encode("utf-8")).hexdigest()[:16]
        self.embeddings_cache_dir.mkdir(parents=True, exist_ok=True)
        model_safe = self.embedding_model_name.replace("/", "_").replace("\\", "_")
        emb_file = self.embeddings_cache_dir / f"{model_safe}_{corpus_hash}.npy"
        meta_file = self.embeddings_cache_dir / f"{model_safe}_{corpus_hash}_metadata.json"
        return emb_file, meta_file

    def _save_embeddings(self, embeddings: np.ndarray, sentences: List[str], labels: List[str]) -> None:
        emb_file, meta_file = self._cache_paths(sentences)
        print(f"Saving embeddings to {emb_file}...")
        np.save(emb_file, embeddings)
        metadata = {
            "embedding_model": self.embedding_model_name,
            "num_sentences": len(sentences),
            "embedding_dimension": embeddings.shape[1],
            "sentences": sentences,
            "labels": labels,
        }
        with meta_file.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, ensure_ascii=False)
        print("Embeddings cached.")

    def _load_embeddings(self, sentences: List[str]) -> Optional[np.ndarray]:
        emb_file, meta_file = self._cache_paths(sentences)
        if not emb_file.exists() or not meta_file.exists():
            return None

        with meta_file.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)

        if metadata.get("embedding_model") != self.embedding_model_name:
            print("Embedding model changed. Recomputing embeddings...")
            return None
        if metadata.get("num_sentences") != len(sentences):
            print("Embedding corpus size changed. Recomputing embeddings...")
            return None
        cached_sentences = metadata.get("sentences") or []
        if not cached_sentences or cached_sentences[0] != sentences[0] or cached_sentences[-1] != sentences[-1]:
            print("Embedding corpus content changed. Recomputing embeddings...")
            return None

        print(f"Loading embeddings from cache: {emb_file}")
        return np.load(emb_file)

    # --------------------- Index / retrieval --------------------------- #
    def build_index(
        self,
        corpus_sentences: List[str],
        corpus_labels: List[str],
        force_rebuild: bool = False,
    ) -> None:
        print(f"Building FAISS index for {len(corpus_sentences)} sentences...")
        self.corpus_sentences = corpus_sentences
        self.corpus_labels = corpus_labels

        embeddings = None if force_rebuild else self._load_embeddings(corpus_sentences)
        if embeddings is None:
            print("Generating embeddings...")
            embeddings = self.embedding_model.encode(
                corpus_sentences, show_progress_bar=True, convert_to_numpy=True
            )
            self._save_embeddings(embeddings, corpus_sentences, corpus_labels)

        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings.astype("float32"))
        print(f"FAISS index ready with {self.index.ntotal} vectors.")

    def retrieve_similar(self, sentence: str) -> List[Tuple[str, str, float]]:
        if self.index is None:
            raise ValueError("Index not built. Call build_index().")
        query = self.embedding_model.encode([sentence], convert_to_numpy=True).astype("float32")
        distances, indices = self.index.search(query, self.top_k)
        neighbors: List[Tuple[str, str, float]] = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.corpus_sentences):
                neighbors.append((self.corpus_sentences[idx], self.corpus_labels[idx], float(dist)))
        return neighbors

    # --------------------- Prompt helpers ------------------------------ #
    @staticmethod
    def _extract_label(text: str) -> Optional[str]:
        cleaned = re.sub(r"[^\w\s]", " ", text.lower())
        for label in VALID_LABELS:
            if re.search(rf"\b{label}\b", cleaned):
                return label
        return None

    def _build_prompt(self, sentence: str, neighbors: List[Tuple[str, str, float]]) -> Tuple[str, str]:
        context_lines = [f"[{idx+1}] {s}" for idx, (s, _lbl, _dist) in enumerate(neighbors)]
        context_block = "\n".join(context_lines) if context_lines else "(No similar sentences)"

        system_prompt = (
            "You are a precise financial sentiment classifier. "
            "Always reply with exactly one word: negative, neutral, or positive."
        )
        user_prompt = (
            f"CONTEXT (similar labeled examples):\n{context_block}\n\n"
            f'SENTENCE: "{sentence}"\n\n'
            "Answer with only the sentiment word."
        )
        return system_prompt, user_prompt

    # --------------------- LLM inference -------------------------------- #
    def predict_single(
        self,
        sentence: str,
        max_retries: int = 3,
    ) -> Tuple[Optional[str], float, List[Tuple[str, str, float]]]:
        neighbors = self.retrieve_similar(sentence)
        system_prompt, user_prompt = self._build_prompt(sentence, neighbors)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        for attempt in range(max_retries):
            payload = {
                "model": self.groq_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 10,
            }
            try:
                resp = requests.post(GROQ_ENDPOINT, headers=headers, json=payload, timeout=60)
                if resp.status_code == 429:
                    raise RuntimeError("429")
                resp.raise_for_status()
                data = resp.json()
                message = data["choices"][0]["message"]["content"] or ""
                label = self._extract_label(message)
                if label:
                    return label, 1.0, neighbors
                if attempt < max_retries - 1:
                    time.sleep(1)
            except Exception as exc:
                if "429" in str(exc):
                    backoff = min(5 * (attempt + 1), 30)
                    print(f"Groq rate limit hit. Sleeping {backoff} seconds...")
                    time.sleep(backoff)
                elif attempt < max_retries - 1:
                    print(f"Groq error: {exc}. Retrying in 1s...")
                    time.sleep(1)
                else:
                    print(f"Final Groq error for '{sentence}': {exc}")
        return None, 0.0, neighbors

    def predict(
        self,
        sentences: List[str],
        log_every: int = 25,
    ) -> List[Tuple[Optional[str], float, List[Tuple[str, str, float]]]]:
        predictions: List[Tuple[Optional[str], float, List[Tuple[str, str, float]]]] = []
        total = len(sentences)
        print(f"[RAG-Groq] Starting inference on {total} sentences...")
        start = time.time()

        for idx, sentence in enumerate(sentences, 1):
            label, confidence, context = self.predict_single(sentence)
            if label is None:
                label, confidence = "neutral", 0.5
            predictions.append((label, confidence, context))

            time.sleep(self.request_interval)

            if idx % log_every == 0 or idx == total:
                elapsed = time.time() - start
                rate = idx / elapsed if elapsed else 0
                eta = (total - idx) / rate if rate else 0
                print(
                    f"[RAG-Groq] Processed {idx}/{total} sentences "
                    f"({rate:.2f} sent/sec, ETA {eta/60:.2f} min)"
                )

        return predictions


# --------------------- Metrics / CLI ----------------------------------- #
def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, object]:
    labels = sorted(VALID_LABELS)
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "accuracy": float(accuracy),
        "precision": {label: report[label]["precision"] for label in labels},
        "recall": {label: report[label]["recall"] for label in labels},
        "f1": {label: report[label]["f1-score"] for label in labels},
        "confusion_matrix": cm,
        "classification_report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG-enhanced sentiment analysis using Groq's Llama models."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--api-key", type=str, help="Groq API key (or set GROQ_API_KEY env var)")
    parser.add_argument("--groq-model", type=str, default=DEFAULT_GROQ_MODEL)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES)
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Fraction of samples reserved for evaluation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed for sampling/splitting",
    )
    parser.add_argument(
        "--request-interval",
        type=float,
        default=DEFAULT_REQUEST_INTERVAL,
        help="Seconds to sleep between Groq calls (increase if you hit rate limits)",
    )
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--predictions-csv", type=Path, default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument(
        "--embeddings-cache-dir",
        type=Path,
        default=DEFAULT_EMBEDDINGS_DIR,
        help="Directory for cached embeddings",
    )
    parser.add_argument(
        "--force-rebuild-embeddings",
        action="store_true",
        help="Regenerate embeddings even if cache exists",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("GROQ_API_KEY") or DEFAULT_GROQ_API_KEY
    if not api_key:
        raise ValueError("Groq API key required. Use --api-key or set GROQ_API_KEY.")

    print(f"Loading dataset from {args.input_csv}...")
    df = pd.read_csv(args.input_csv)
    limit = args.max_samples or DEFAULT_MAX_SAMPLES
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=args.seed).reset_index(drop=True)
        print(f"Randomly sampled {limit} rows (seed={args.seed}).")

    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["label"],
    )
    print(
        f"Train/Test split sizes: {len(train_df)} train / {len(test_df)} test "
        f"(test_size={args.test_size})."
    )

    train_sentences = train_df["sentence"].tolist()
    train_labels = train_df["label"].tolist()
    test_sentences = test_df["sentence"].tolist()
    test_labels = test_df["label"].tolist()

    analyzer = RAGGroqSentimentAnalyzer(
        api_key=api_key,
        embedding_model=args.embedding_model,
        top_k=args.top_k,
        groq_model=args.groq_model,
        embeddings_cache_dir=args.embeddings_cache_dir,
        request_interval=args.request_interval,
    )

    print("\n" + "=" * 60)
    print("Building / loading embeddings + FAISS index (train split)...")
    print("=" * 60)
    analyzer.build_index(
        train_sentences,
        train_labels,
        force_rebuild=args.force_rebuild_embeddings,
    )

    print("\n" + "=" * 60)
    print("Running Groq RAG sentiment inference on test split...")
    print("=" * 60)
    predictions = analyzer.predict(test_sentences)

    pred_labels = [label for label, _, _ in predictions]
    confidences = [conf for _, conf, _ in predictions]
    contexts_json = [
        json.dumps([{"sentence": s, "label": l, "distance": d} for s, l, d in ctx], ensure_ascii=False)
        for _, _, ctx in predictions
    ]

    metrics = compute_metrics(test_labels, pred_labels)
    results_df = pd.DataFrame(
        {
            "sentence": test_sentences,
            "true_label": test_labels,
            "predicted_label": pred_labels,
            "confidence": confidences,
            "retrieved_context": contexts_json,
        }
    )

    args.predictions_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.predictions_csv, index=False)

    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics_json.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print("\n" + "=" * 60)
    print("Groq RAG Sentiment Results")
    print("=" * 60)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    for label, score in metrics["f1"].items():
        print(f"  F1 {label}: {score:.4f}")
    print(f"\nPredictions saved to {args.predictions_csv}")
    print(f"Metrics saved to {args.metrics_json}")


if __name__ == "__main__":
    main()


