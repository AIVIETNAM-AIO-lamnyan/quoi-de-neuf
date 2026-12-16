from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

# Texts are pyvi-segmented: tokens are single words or compounds such as "bóng_đá"
from src.pipeline.embeddings.common import SEG_TOKEN_PATTERN as TOKEN_PATTERN


def evaluate_clustering(
    embeddings: np.ndarray,
    labels: np.ndarray,
    inertia: float | None = None,
    distance_metric: str = "cosine",
) -> dict[str, Any]:
    """Compute intrinsic clustering metrics (Silhouette Cosine, DBI, CH, Inertia)."""
    total_samples = int(len(labels))
    non_noise_mask = labels != -1
    eval_embeddings = embeddings[non_noise_mask]
    eval_labels = labels[non_noise_mask]

    unique_clusters = sorted(int(c) for c in set(eval_labels))
    n_clusters = len(unique_clusters)
    cluster_sizes = [int(np.sum(eval_labels == c)) for c in unique_clusters]

    min_size = min(cluster_sizes) if cluster_sizes else 0
    max_size = max(cluster_sizes) if cluster_sizes else 0
    mean_size = float(np.mean(cluster_sizes)) if cluster_sizes else 0.0
    balance_ratio = float(min_size / max(1, max_size))

    metrics: dict[str, Any] = {
        "n_clusters": n_clusters,
        "total_samples": total_samples,
        "min_cluster_size": min_size,
        "max_cluster_size": max_size,
        "mean_cluster_size": round(mean_size, 2),
        "balance_ratio": round(balance_ratio, 4),
        "silhouette_cosine": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
        "inertia": round(float(inertia), 4) if inertia is not None else None,
        "intra_cluster_cosine": None,
    }

    if n_clusters < 2 or len(eval_labels) <= n_clusters:
        return metrics

    metrics["silhouette_cosine"] = round(
        float(silhouette_score(eval_embeddings, eval_labels, metric=distance_metric)),
        4,
    )
    metrics["davies_bouldin"] = round(
        float(davies_bouldin_score(eval_embeddings, eval_labels)),
        4,
    )
    metrics["calinski_harabasz"] = round(
        float(calinski_harabasz_score(eval_embeddings, eval_labels)),
        2,
    )

    # Mean cosine similarity between points and their normalized cluster centroid
    sims: list[float] = []
    for c in unique_clusters:
        pts = eval_embeddings[eval_labels == c]
        if len(pts) == 0:
            continue
        centroid = np.mean(pts, axis=0)
        c_norm = np.linalg.norm(centroid)
        if c_norm == 0:
            continue
        centroid = centroid / c_norm
        pts_norm = np.linalg.norm(pts, axis=1, keepdims=True)
        pts_norm[pts_norm == 0] = 1.0
        unit_pts = pts / pts_norm
        sims.append(float(np.mean(unit_pts @ centroid)))

    if sims:
        metrics["intra_cluster_cosine"] = round(float(np.mean(sims)), 4)

    return metrics


class ClassTFIDF:
    """Class-based TF-IDF (c-TF-IDF) for extracting distinctive cluster keywords."""

    def __init__(
        self,
        stop_words: list[str] | None = None,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_df: float = 0.85,
        max_features: int = 5000,
    ) -> None:
        self.vectorizer = CountVectorizer(
            stop_words=stop_words,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            token_pattern=TOKEN_PATTERN,
        )
        self.words: np.ndarray = np.array([])
        self.c_tf_idf: np.ndarray | None = None

    def fit_transform(self, cluster_docs: list[str]) -> np.ndarray:
        """Compute W_{x, c} = tf_{x, c} * log(1 + A / f_x) across cluster documents."""
        counts = self.vectorizer.fit_transform(cluster_docs).toarray()
        self.words = np.array(self.vectorizer.get_feature_names_out())

        words_per_cluster = counts.sum(axis=1, keepdims=True)
        words_per_cluster[words_per_cluster == 0] = 1

        tf = counts / words_per_cluster
        f_x = counts.sum(axis=0)
        avg_words = counts.sum() / max(1, counts.shape[0])
        idf = np.log(1.0 + (avg_words / np.maximum(1, f_x)))

        self.c_tf_idf = tf * idf
        return self.c_tf_idf

    def get_top_words(self, cluster_idx: int, top_n: int = 10) -> list[tuple[str, float]]:
        """Return top N (keyword, score) pairs for a cluster index."""
        if self.c_tf_idf is None or cluster_idx >= self.c_tf_idf.shape[0]:
            return []

        scores = self.c_tf_idf[cluster_idx]
        # Fetch extra candidates so redundant unigrams subsumed by higher-ranked bigrams can be skipped
        candidate_indices = scores.argsort()[::-1][: top_n * 3]
        selected: list[tuple[str, float]] = []
        selected_terms: list[str] = []

        for idx in candidate_indices:
            score = float(scores[idx])
            if score <= 0:
                break
            term = str(self.words[idx])
            parts = term.split()
            # Skip repeated-word bigrams (e.g. "yêu yêu", "size size")
            if len(parts) == 2 and parts[0] == parts[1]:
                continue
            # Skip single token if it is already part of an already-selected higher-scoring bigram
            if len(parts) == 1 and any(term in prev.split() for prev in selected_terms):
                continue
            selected.append((term, round(score, 6)))
            selected_terms.append(term)
            if len(selected) >= top_n:
                break

        return selected


def extract_cluster_topics(
    texts: list[str],
    labels: np.ndarray,
    stop_words: list[str],
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
    max_df: float = 0.85,
    min_corpus_df: int = 3,
    max_features: int = 5000,
    top_k_words: int = 10,
) -> dict[int, dict[str, Any]]:
    """Extract Top-K c-TF-IDF keywords and scores for every valid cluster."""
    valid_labels = sorted(int(c) for c in set(labels) if c != -1)
    if not valid_labels:
        return {}

    cluster_docs = [
        " ".join(texts[i] for i in range(len(texts)) if labels[i] == c)
        for c in valid_labels
    ]

    # Restrict candidate terms to those appearing in at least min_corpus_df posts
    corpus_vocab = None
    if min_corpus_df > 1 and len(texts) >= min_corpus_df:
        corpus_cv = CountVectorizer(
            stop_words=stop_words,
            ngram_range=ngram_range,
            min_df=min_corpus_df,
            max_df=max_df,
            max_features=max_features,
            token_pattern=TOKEN_PATTERN,
        )
        corpus_cv.fit(texts)
        corpus_vocab = corpus_cv.get_feature_names_out().tolist()

    ctfidf = ClassTFIDF(
        stop_words=stop_words,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
    )
    if corpus_vocab:
        ctfidf.vectorizer.set_params(vocabulary=corpus_vocab, stop_words=None, min_df=1, max_df=1.0)
    ctfidf.fit_transform(cluster_docs)

    topics: dict[int, dict[str, Any]] = {}
    for idx, c in enumerate(valid_labels):
        top_scored = ctfidf.get_top_words(idx, top_n=top_k_words)
        keywords = [w for w, _ in top_scored]
        topics[c] = {
            "cluster_id": c,
            "size": int(np.sum(labels == c)),
            "keywords": keywords,
            "keyword_string": ", ".join(keywords),
            "keywords_scored": [
                {"term": term, "score": score} for term, score in top_scored
            ],
        }
    return topics


def compute_semantic_scores(post_vectors: np.ndarray, term_vectors: np.ndarray) -> np.ndarray:
    """Cosine to the centroid of the cluster's unit-length Bi-encoder post vectors."""
    centroid = normalize(post_vectors).mean(axis=0, keepdims=True)
    return cosine_similarity(term_vectors, centroid).ravel()


def compute_hybrid_scores(
    ctfidf: np.ndarray, semantic: np.ndarray, semantic_weight: float
) -> np.ndarray:
    """Min-max scale each signal within one candidate list. Constant signals get 0.5."""
    if not 0 <= semantic_weight <= 1:
        raise ValueError("semantic_weight must be in [0, 1]")
    lexical = _minmax(pd.Series(ctfidf)).to_numpy()
    similarity = _minmax(pd.Series(semantic)).to_numpy()
    return (1 - semantic_weight) * lexical + semantic_weight * similarity


def select_mmr(
    relevance: np.ndarray, term_vectors: np.ndarray, top_k: int, mmr_lambda: float
) -> list[tuple[int, float]]:
    """Return candidate indices and their scores at selection time, in greedy MMR order."""
    if not 0 <= mmr_lambda <= 1:
        raise ValueError("mmr_lambda must be in [0, 1]")
    if top_k < 1 or not len(relevance):
        return []
    similarities = cosine_similarity(term_vectors)
    # Start with the most relevant term even when lambda is zero.
    first = int(np.argmax(relevance))
    selected = [(first, float(relevance[first]))]
    used = np.zeros(len(relevance), dtype=bool)
    used[first] = True
    while len(selected) < min(top_k, len(relevance)):
        redundancy = similarities[:, used].max(axis=1)
        scores = mmr_lambda * relevance - (1 - mmr_lambda) * redundancy
        scores[used] = -np.inf
        idx = int(np.argmax(scores))
        selected.append((idx, float(scores[idx])))
        used[idx] = True
    return selected


def rerank_cluster_topics(
    topics: dict[int, dict[str, Any]],
    labels: np.ndarray,
    post_vectors: np.ndarray,
    term_vectors: dict[str, np.ndarray],
    *,
    top_k_words: int,
    semantic_weight: float,
    mmr_lambda: float,
) -> dict[int, dict[str, Any]]:
    """Build display topics without changing the c-TF-IDF topics used for evaluation."""
    result = {}
    for cid, topic in topics.items():
        # Different pyvi segmentations can render as the same phrase in a legend.
        candidates = {}
        for item in topic["keywords_scored"]:
            candidates.setdefault(item["term"].replace("_", " "), item)
        items = list(candidates.values())
        if not items:
            result[cid] = topic.copy()
            continue
        vectors = np.stack([term_vectors[item["term"]] for item in items])
        lexical = np.array([item["score"] for item in items])
        semantic = compute_semantic_scores(post_vectors[labels == cid], vectors)
        hybrid = compute_hybrid_scores(lexical, semantic, semantic_weight)
        selected = select_mmr(hybrid, vectors, top_k_words, mmr_lambda)
        scored = [
            {"term": items[i]["term"], "ctfidf": float(lexical[i]),
             "semantic": float(semantic[i]), "hybrid": float(hybrid[i]), "score": score}
            for i, score in selected
        ]
        terms = [item["term"] for item in scored]
        result[cid] = {
            **topic, "keywords": terms, "keyword_string": ", ".join(terms),
            "keywords_scored": scored,
        }
    return result


def compute_topic_diversity(topics: dict[int, dict[str, Any]], top_k: int) -> float:
    """Compute TD = |union of Top-K keywords| / (N * K)."""
    valid_topics = [t for cid, t in topics.items() if cid != -1]
    if not valid_topics or top_k <= 0:
        return 0.0

    all_keywords: list[str] = []
    for t in valid_topics:
        all_keywords.extend(t["keywords"][:top_k])

    denominator = len(valid_topics) * top_k
    if denominator == 0:
        return 0.0
    return round(len(set(all_keywords)) / denominator, 4)


def compute_topic_coherence_npmi(
    texts: list[str],
    topics: dict[int, dict[str, Any]],
    top_k: int = 10,
    eps: float = 1e-12,
) -> tuple[float, dict[int, float]]:
    """Compute average NPMI coherence across corpus document co-occurrences."""
    valid_cids = sorted(cid for cid in topics if cid != -1)
    if not valid_cids or not texts:
        return 0.0, {}

    vocab = sorted(
        {kw for cid in valid_cids for kw in topics[cid]["keywords"][:top_k]}
    )
    if not vocab:
        return 0.0, {cid: 0.0 for cid in valid_cids}

    # Binary document-term matrix over the extracted topic keywords (supports 1-grams and 2-grams)
    max_ngram = max(len(term.split()) for term in vocab)
    cv = CountVectorizer(
        vocabulary=vocab,
        ngram_range=(1, max_ngram),
        binary=True,
        lowercase=True,
        token_pattern=TOKEN_PATTERN,
    )
    dtm = cv.transform(texts)  # shape: (N_docs, |vocab|)
    n_docs = float(dtm.shape[0])

    # Co-occurrence matrix C[i, j] = number of docs containing both term i and term j
    cooc = (dtm.T @ dtm).toarray().astype(np.float64)
    doc_freq = np.diag(cooc).copy()
    term_to_idx = {term: idx for idx, term in enumerate(vocab)}

    per_cluster_npmi: dict[int, float] = {}
    for cid in valid_cids:
        kws = topics[cid]["keywords"][:top_k]
        pair_scores: list[float] = []
        for i in range(len(kws)):
            idx_i = term_to_idx.get(kws[i])
            if idx_i is None or doc_freq[idx_i] == 0:
                continue
            p_i = doc_freq[idx_i] / n_docs
            for j in range(i + 1, len(kws)):
                idx_j = term_to_idx.get(kws[j])
                if idx_j is None or doc_freq[idx_j] == 0:
                    continue
                p_j = doc_freq[idx_j] / n_docs
                p_ij = cooc[idx_i, idx_j] / n_docs
                if p_ij <= 0:
                    pair_scores.append(-1.0)
                else:
                    pmi = math.log((p_ij + eps) / (p_i * p_j + eps))
                    npmi = pmi / (-math.log(p_ij + eps))
                    pair_scores.append(max(-1.0, min(1.0, npmi)))

        per_cluster_npmi[cid] = (
            round(float(np.mean(pair_scores)), 4) if pair_scores else 0.0
        )

    overall_npmi = (
        round(float(np.mean(list(per_cluster_npmi.values()))), 4)
        if per_cluster_npmi
        else 0.0
    )
    return overall_npmi, per_cluster_npmi


def _minmax(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    valid = series.dropna()
    if valid.empty or valid.max() == valid.min():
        return pd.Series(0.5, index=series.index)
    scaled = (series - valid.min()) / (valid.max() - valid.min())
    return scaled if higher_is_better else (1.0 - scaled)


# Composite-score metrics: column -> higher is better
COMPOSITE_METRICS = {
    "silhouette_cosine": True,
    "davies_bouldin": False,
    "calinski_harabasz": True,
    "topic_coherence_npmi": True,
    "topic_diversity": True,
}


def score_and_select_best(
    results_df: pd.DataFrame,
    weights: dict[str, float],
    target_min_td: float = 0.5,
) -> pd.DataFrame:
    """Rank k configurations with a weighted composite of min-max normalized metrics.

    weights: metric column -> weight, for any subset of COMPOSITE_METRICS. Each metric is min-max scaled
    over the configurations in results_df (so scores are relative to the swept range).
    """
    unknown = set(weights) - set(COMPOSITE_METRICS)
    if unknown:
        raise ValueError(f"Unknown composite metrics {sorted(unknown)}; choose from {list(COMPOSITE_METRICS)}")
    df = results_df.copy()
    normalized = {
        col: _minmax(df[col], higher_is_better=COMPOSITE_METRICS[col]) for col in weights
    }

    scores: list[float] = []
    for idx, row in df.iterrows():
        if pd.isna(row["silhouette_cosine"]) or row["n_clusters"] < 2:
            scores.append(-999.0)
            continue

        score = sum(w * float(normalized[col].loc[idx]) for col, w in weights.items())

        # Penalize if topic diversity violates the >= 0.5 criterion or a cluster dominates > 60%
        if float(row["topic_diversity"]) < target_min_td:
            score -= 0.25
        max_ratio = float(row["max_cluster_size"]) / max(1, int(row["total_samples"]))
        if max_ratio > 0.60:
            score -= 0.30

        scores.append(round(score, 4))

    df["composite_score"] = scores
    best_idx = df["composite_score"].idxmax()
    df["is_best"] = False
    df.loc[best_idx, "is_best"] = True
    return df
