"""Agglomerative (hierarchical) clustering with a predict step for unseen posts.

scikit-learn's AgglomerativeClustering only labels the points it was fitted on. To score val/test,
each cluster is summarised by the L2-normalised mean of its train vectors, and a new post goes to the
centroid with the highest cosine similarity.

A post with no known word has an all-zero vector (a few per fold with tfidf_svd), which cosine distance
cannot handle: the hierarchy is built without those posts, and they are labelled by predict afterwards.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import AgglomerativeClustering

NAME = "agglomerative"


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


class AgglomerativeNearestCentroid(ClusterMixin, BaseEstimator):
    def __init__(self, n_clusters: int = 8, linkage: str = "ward", metric: str = "euclidean") -> None:
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.metric = metric

    def fit(self, X: np.ndarray, y: Any = None) -> "AgglomerativeNearestCentroid":
        X = np.asarray(X, dtype=np.float64)
        metric = "euclidean" if self.linkage == "ward" else self.metric
        nonzero = np.linalg.norm(X, axis=1) > 0
        labels = AgglomerativeClustering(
            n_clusters=self.n_clusters,
            linkage=self.linkage,
            metric=metric,
        ).fit_predict(X[nonzero])
        self.cluster_ids_ = np.unique(labels)
        centroids = np.vstack([X[nonzero][labels == c].mean(axis=0) for c in self.cluster_ids_])
        self.centroids_ = _l2_normalize(centroids)
        self.labels_ = self.predict(X)
        self.labels_[nonzero] = labels
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        sims = _l2_normalize(np.asarray(X, dtype=np.float64)) @ self.centroids_.T
        return self.cluster_ids_[np.argmax(sims, axis=1)]


def suggest_params(trial: optuna.Trial, space: dict[str, Any]) -> dict[str, Any]:
    """Sample one configuration from [hyperparams.agglomerative]. Ward only supports euclidean."""
    linkage = trial.suggest_categorical("linkage", list(space["linkage"]))
    metric = "euclidean" if linkage == "ward" else trial.suggest_categorical("metric", list(space["metric"]))
    return {
        # Log scale: most trials land on small k, where S0 peaks, and the range still reaches its upper end
        "n_clusters": trial.suggest_int("n_clusters", *space["n_clusters"], log=True),
        "linkage": linkage,
        "metric": metric,
    }


def build(params: dict[str, Any], seed: int) -> AgglomerativeNearestCentroid:
    # Deterministic: no seed needed
    return AgglomerativeNearestCentroid(**params)
