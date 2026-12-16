"""K-Means clustering for the TF-IDF + SVD baseline."""

from typing import Any

import optuna
from sklearn.cluster import KMeans

NAME = "kmeans"


def suggest_params(trial: optuna.Trial, space: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_clusters": trial.suggest_int("n_clusters", *space["n_clusters"], log=True),
        "init": trial.suggest_categorical("init", space["init"]),
        "n_init": trial.suggest_categorical("n_init", space["n_init"]),
        "tol": trial.suggest_float("tol", *space["tol"], log=True),
        "max_iter": space["max_iter"],
    }


def build(params: dict[str, Any], seed: int) -> KMeans:
    return KMeans(**params, random_state=seed)
