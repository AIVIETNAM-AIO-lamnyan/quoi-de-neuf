"""Clustering models for tuning, and saving/loading the final (frozen) one.

Each model module exposes:
    NAME
    suggest_params(trial, space) -> dict   # sample from [hyperparams.<NAME>] in CONFIG.toml
    build(params, seed) -> estimator       # with fit(X) and predict(X)
Add DBSCAN / KMeans by writing such a module and registering it in REGISTRY.

Only vectors go in and out of a model: embeddings are read from data/embeddings/ (see
src/pipeline/fold_data.py), nothing here computes them.

Every study (embedding, model, fold) is frozen twice, once per vector space, and the selected model is
copied to final/:

    <tuning.saved_model_dir>/frozen/<embedding>/<model>/fold{i}/fold/       fitted on fold{i}/train.npy
    <tuning.saved_model_dir>/frozen/<embedding>/<model>/fold{i}/trainval/   fitted on the fold's train rows of trainval.npy
    <tuning.saved_model_dir>/final/                                         the selected model (a "trainval" one)

  - "fold":     exactly the model that was tuned. It only fits the vectors of that fold (its val set).
  - "trainval": the same theta* refitted in the trainval space, so it can score test.npy.

Each folder holds model.joblib (the fitted estimator) and meta.json (embedding, model, fold, space, params,
seed, embedding_info {"dim": ...}, scores, versions). The "frozen" subfolder keeps these apart from the
downloaded models in saved_model/phow2v and saved_model/vietnamese-bi-encoder.
"""

from __future__ import annotations

import json
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning

from src.models import agglomerative, gmm

REGISTRY = {module.NAME: module for module in (gmm, agglomerative)}

REPO_ROOT = Path(__file__).resolve().parents[2]

# Vector space a frozen model was fitted in (see the module docstring)
SPACES = ("fold", "trainval")


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def frozen_dir(config: dict[str, Any], embedding: str, model: str, fold: int, space: str) -> Path:
    if space not in SPACES:
        raise ValueError(f"Unknown space '{space}', expected one of {SPACES}.")
    base = _resolve(config["tuning"]["saved_model_dir"]) / "frozen"
    return base / embedding / model / f"fold{fold}" / space


def final_dir(config: dict[str, Any]) -> Path:
    return _resolve(config["tuning"]["saved_model_dir"]) / "final"


def fit_model(model_name: str, params: dict[str, Any], X: np.ndarray, seed: int) -> Any:
    """Build `model_name` with `params` and fit it on X. Used by tuning (train) and testing (refit)."""
    if model_name not in REGISTRY:
        raise ValueError(f"Unknown model '{model_name}', expected one of {sorted(REGISTRY)}.")
    with warnings.catch_warnings():
        # GMM often stops at max_iter on small data; the trial is still scored
        warnings.simplefilter("ignore", ConvergenceWarning)
        return REGISTRY[model_name].build(params, seed).fit(np.asarray(X, dtype=np.float64))


def save_frozen(out_dir: Path, model: Any, meta: dict[str, Any]) -> None:
    """Write model.joblib and meta.json to out_dir. Package versions are added to meta if missing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {**meta}
    meta.setdefault("versions", {pkg: version(pkg) for pkg in ("scikit-learn", "numpy")})
    joblib.dump(model, out_dir / "model.joblib")
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def load_frozen_dir(path: Path) -> tuple[Any, dict[str, Any]]:
    if not (path / "model.joblib").exists():
        raise FileNotFoundError(f"No frozen model in {path}. Run script/tune.sh first.")
    model = joblib.load(path / "model.joblib")
    with open(path / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def load_frozen(
    config: dict[str, Any], embedding: str, model: str, fold: int, space: str
) -> tuple[Any, dict[str, Any]]:
    return load_frozen_dir(frozen_dir(config, embedding, model, fold, space))


class FinalModel:
    """The selected configuration, frozen. Assigns clusters to vectors.

    predict(X) takes vectors of the same embedding branch, in the trainval space (the rows of
    data/embeddings/<branch>/trainval.npy and test.npy). It does not take raw text: the branch that
    makes the vectors is not saved here, so new posts must go through src/pipeline/embeddings/ first.
    """

    def __init__(self, config: dict[str, Any] | None = None, path: str | Path | None = None) -> None:
        if (config is None) == (path is None):
            raise ValueError("Give either config (loads <tuning.saved_model_dir>/final) or path.")
        self.model, self.meta = load_frozen_dir(final_dir(config) if config is not None else _resolve(path))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        dim = self.meta.get("embedding_info", {}).get("dim")
        if X.ndim != 2 or (dim is not None and X.shape[1] != dim):
            raise ValueError(
                f"Expected vectors of shape (n, {dim}) from the '{self.meta.get('embedding')}' embedding, "
                f"got {X.shape}."
            )
        return self.model.predict(X)
