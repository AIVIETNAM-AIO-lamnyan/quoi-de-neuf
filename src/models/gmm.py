"""Gaussian Mixture Model: soft clustering, each post goes to its most likely component (GMM.predict)."""

from __future__ import annotations

from typing import Any

import optuna
from sklearn.mixture import GaussianMixture

NAME = "gmm"


def suggest_params(trial: optuna.Trial, space: dict[str, Any]) -> dict[str, Any]:
    """Sample one configuration from [hyperparams.gmm]."""
    return {
        # Log scale: most trials land on small k, where S0 peaks, and the range still reaches its upper end
        "n_components": trial.suggest_int("n_components", *space["n_components"], log=True),
        "covariance_type": trial.suggest_categorical("covariance_type", list(space["covariance_type"])),
        "reg_covar": trial.suggest_float("reg_covar", *space["reg_covar"], log=True),
        "init_params": trial.suggest_categorical("init_params", list(space["init_params"])),
        "n_init": int(space.get("n_init", 3)),
        "max_iter": int(space.get("max_iter", 300)),
    }


def build(params: dict[str, Any], seed: int) -> GaussianMixture:
    return GaussianMixture(**params, random_state=seed)
