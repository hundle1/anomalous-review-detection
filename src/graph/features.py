"""
Modular feature extraction for Graph Mining (M2 Text Similarity & M4 Inconsistency Score).

Designed so that TF-IDF + VADER (fast baseline, no GPU required) can later be seamlessly
replaced by SBERT embeddings (.npy) and SBERT inconsistency scores (.parquet) from the NLP team.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logger = logging.getLogger("graph_features")


def compute_tfidf_features(texts: pd.Series, max_features: int = 15000) -> sparse.csr_matrix:
    """
    Compute L2-normalized TF-IDF matrix (sublinear_tf=True).
    Because rows are L2-normalized, X_sub @ X_sub.T directly yields exact Cosine Similarity.
    """
    logger.info("Fitting TF-IDF vectorizer (max_features=%d, sublinear_tf=True) on %d reviews...", max_features, len(texts))
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        norm="l2",
    )
    matrix = vectorizer.fit_transform(texts.fillna("").astype(str))
    logger.info("TF-IDF matrix shape: %s (nnz=%d)", matrix.shape, matrix.nnz)
    return matrix.tocsr()


def compute_vader_inconsistency(df: pd.DataFrame) -> np.ndarray:
    """
    Compute per-review inconsistency score in [0, 1] using VADER compound sentiment:
      rating_norm = (star_rating - 3) / 2   in [-1, 1]
      inconsistency_score = |rating_norm - compound| / 2   in [0, 1]
    """
    logger.info("Computing VADER sentiment & inconsistency_score for %d reviews...", len(df))
    analyzer = SentimentIntensityAnalyzer()
    texts = df["review_content"].fillna("").astype(str).tolist()
    compounds = np.fromiter(
        (analyzer.polarity_scores(t)["compound"] for t in texts),
        dtype=np.float32,
        count=len(texts),
    )
    ratings = df["star_rating"].to_numpy(dtype=np.float32)
    rating_norm = (ratings - 3.0) / 2.0
    inconsistency = np.abs(rating_norm - compounds) / 2.0
    logger.info(
        "Inconsistency score stats: mean=%.4f, median=%.4f, P90=%.4f, max=%.4f",
        float(inconsistency.mean()),
        float(np.median(inconsistency)),
        float(np.percentile(inconsistency, 90)),
        float(inconsistency.max()),
    )
    return inconsistency


def load_or_compute_features(
    df: pd.DataFrame,
    sbert_embeddings_path: Path | None = None,
    sbert_inconsistency_path: Path | None = None,
    tfidf_max_features: int = 15000,
) -> tuple[sparse.csr_matrix | np.ndarray, np.ndarray]:
    """
    Modular entrypoint:
      - If SBERT embeddings / inconsistency files are provided by the NLP team, load them.
      - Otherwise compute fast TF-IDF + VADER features on the fly.
    """
    if sbert_embeddings_path is not None and sbert_embeddings_path.exists():
        logger.info("Loading precomputed SBERT embeddings from %s", sbert_embeddings_path)
        emb = np.load(sbert_embeddings_path).astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.clip(norms, 1e-8, None)
        text_repr: sparse.csr_matrix | np.ndarray = emb
    else:
        text_repr = compute_tfidf_features(df["clean_content"], max_features=tfidf_max_features)

    if sbert_inconsistency_path is not None and sbert_inconsistency_path.exists():
        logger.info("Loading precomputed SBERT inconsistency scores from %s", sbert_inconsistency_path)
        inc_df = pd.read_parquet(sbert_inconsistency_path)
        merged = df[["review_id"]].merge(inc_df[["review_id", "inconsistency_score"]], on="review_id", how="left")
        inconsistency = merged["inconsistency_score"].fillna(0.0).to_numpy(dtype=np.float32)
    else:
        inconsistency = compute_vader_inconsistency(df)

    return text_repr, inconsistency
