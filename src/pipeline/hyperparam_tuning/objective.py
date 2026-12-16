"""Objective S0 shared by every clustering model, so their scores can be compared.

S1..S5 = Silhouette (cosine), Davies-Bouldin, Calinski-Harabasz, Topic Diversity, Topic Coherence (NPMI),
each mapped to [0, 1] with a fixed formula (not min-max over trials, so a trial's score never depends on
the other trials):

    S1 = (Sil + 1) / 2        S2 = 1 / (1 + DB)        S3 = CH / (CH + c)
    S4 = TD                   S5 = (NPMI + 1) / 2

    C = (S1 + S2 + S3) / 3    T = (S4 + S5) / 2
    S0 = C ** cluster_weight * T ** topic_weight (geometric, sqrt(C*T) at equal weights)

The [objective] section of CONFIG.toml controls both validation and test scoring.
Older configs without between_group_aggregation use the original arithmetic mean.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.evaluation import (
    compute_topic_coherence_npmi,
    compute_topic_diversity,
    evaluate_clustering,
    extract_cluster_topics,
)

SCORE_NAMES = ["S1_sil", "S2_db", "S3_ch", "S4_td", "S5_tc"]


def normalize_scores(raw: dict[str, float], ch_norm_const: float) -> dict[str, float]:
    """Map the 5 raw metrics to [0, 1], higher is better."""
    return {
        "S1_sil": (raw["silhouette_cosine"] + 1.0) / 2.0,
        "S2_db": 1.0 / (1.0 + raw["davies_bouldin"]),
        "S3_ch": raw["calinski_harabasz"] / (raw["calinski_harabasz"] + ch_norm_const),
        "S4_td": raw["topic_diversity"],
        "S5_tc": (raw["topic_coherence_npmi"] + 1.0) / 2.0,
    }


def combine_scores(
    norm: dict[str, float], cluster_weight: float, topic_weight: float, aggregation: str = "geometric"
) -> dict[str, float]:
    """Average within each group, then combine the two unrounded group scores."""
    if min(cluster_weight, topic_weight) < 0 or not math.isclose(cluster_weight + topic_weight, 1.0):
        raise ValueError("Objective weights must be nonnegative and sum to 1.")
    cluster_score = (norm["S1_sil"] + norm["S2_db"] + norm["S3_ch"]) / 3.0
    topic_score = (norm["S4_td"] + norm["S5_tc"]) / 2.0
    if aggregation == "geometric":
        s0 = cluster_score ** cluster_weight * topic_score ** topic_weight
    elif aggregation == "arithmetic":
        s0 = cluster_score * cluster_weight + topic_score * topic_weight
    else:
        raise ValueError(f"Unknown between_group_aggregation: {aggregation!r}")
    return {
        "cluster_score": cluster_score,
        "topic_score": topic_score,
        "S0": s0,
    }


def score_split(
    X: np.ndarray,
    labels: np.ndarray,
    texts: list[str],
    stop_words: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Score one labelled split (val or test): raw metrics, S1..S5, cluster/topic score and S0.

    S0 is 0 when the split has fewer than 2 clusters (the metrics are undefined).
    Noise points (label -1, if any) are left out of S1..S4, so S0 does not penalise them: report
    noise_ratio next to S0 when comparing against models that label every post.
    """
    obj_cfg = config["objective"]
    topic_cfg = config["topic_extraction"]
    top_k = int(topic_cfg["top_k_words"])
    labels = np.asarray(labels)

    clust = evaluate_clustering(
        embeddings=X,
        labels=labels,
        distance_metric=config["evaluation"].get("silhouette_metric", "cosine"),
    )
    result: dict[str, Any] = {
        "n_clusters": clust["n_clusters"],
        "n_samples": clust["total_samples"],
        "noise_ratio": round(float(np.mean(labels == -1)), 4),
        "min_cluster_size": clust["min_cluster_size"],
        "max_cluster_size": clust["max_cluster_size"],
        "silhouette_cosine": clust["silhouette_cosine"],
        "davies_bouldin": clust["davies_bouldin"],
        "calinski_harabasz": clust["calinski_harabasz"],
        "topic_diversity": None,
        "topic_coherence_npmi": None,
        **{name: 0.0 for name in SCORE_NAMES},
        "cluster_score": 0.0,
        "topic_score": 0.0,
        "S0": 0.0,
    }
    if clust["silhouette_cosine"] is None:
        return result

    topics = extract_cluster_topics(
        texts=texts,
        labels=labels,
        stop_words=stop_words,
        ngram_range=tuple(topic_cfg["ngram_range"]),
        min_df=int(topic_cfg["min_df"]),
        max_df=float(topic_cfg["max_df"]),
        min_corpus_df=int(topic_cfg.get("min_corpus_df", 3)),
        max_features=int(topic_cfg["max_features"]),
        top_k_words=top_k,
    )
    result["topic_diversity"] = compute_topic_diversity(topics, top_k=top_k)
    result["topic_coherence_npmi"], _ = compute_topic_coherence_npmi(texts=texts, topics=topics, top_k=top_k)

    norm = normalize_scores(result, float(obj_cfg["ch_norm_const"]))
    result.update({k: round(v, 4) for k, v in norm.items()})
    combined = combine_scores(
        norm,
        cluster_weight=float(obj_cfg["cluster_weight"]),
        topic_weight=float(obj_cfg["topic_weight"]),
        aggregation=obj_cfg.get("between_group_aggregation", "arithmetic"),
    )
    result.update({k: round(v, 4) for k, v in combined.items()})
    return result
