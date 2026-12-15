"""Posts, texts and vectors of each split, for tuning and testing.

Vectors are read from the embedding branches (src/pipeline/embeddings/, made by script/embed.sh):

    <paths.embeddings_dir>/<branch>/fold{i}/{train,val}.{npy,csv}   one fold, fitted on that fold's train
    <paths.embeddings_dir>/<branch>/{trainval,test}.{npy,csv}       fitted on trainval

Each .csv is a copy of the split CSV written together with its .npy, so row i of the .npy is row i
of the .csv. Texts and posts are read from that copy, which keeps them aligned with the vectors.

Fold vectors and test vectors do not live in the same space (an SVD or word statistics fitted on one
fold's train is not the one fitted on trainval), so a model fitted on a fold cannot score test.
The test step therefore refits the best parameters of each study and scores test, both in the
trainval space (option C: same fit set as when tuning, only the vectors change):
  - tuning:  load_fold -> train (fit) and val (score), in the fold's own space
  - testing: load_fold_train_in_trainval (fit on that fold's train rows) and load_test (score)

Texts are the pyvi-segmented column (data.segmented_column) with multi-word stop-phrases removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.pipeline.embeddings.common import resolve, segmented_stopwords, strip_segmented_phrases

TRAINVAL = "trainval"
TEST = "test"


@dataclass
class Split:
    """One split: its posts, cleaned texts and vectors (same row order)."""

    frame: pd.DataFrame
    texts: list[str]
    X: np.ndarray


@dataclass
class FoldData:
    """Everything one tuning study needs: train (fit) and val (score) of one fold."""

    fold: int
    embedding: str
    frames: dict[str, pd.DataFrame]
    texts: dict[str, list[str]]
    X: dict[str, np.ndarray]
    info: dict[str, Any] = field(default_factory=dict)


def load_fold(config: dict[str, Any], embedding: str, fold: int) -> FoldData:
    """Train and val of one fold, vectors from fold{i}/{train,val}.npy."""
    splits = {s: _load(config, embedding, s, fold) for s in ("train", "val")}
    return FoldData(
        fold=fold,
        embedding=embedding,
        frames={s: sp.frame for s, sp in splits.items()},
        texts={s: sp.texts for s, sp in splits.items()},
        X={s: sp.X for s, sp in splits.items()},
        info={"dim": int(splits["train"].X.shape[1])},
    )


def load_trainval(config: dict[str, Any], embedding: str) -> Split:
    """Every fold's train and val posts (fold order), in the same vector space as test."""
    return _load(config, embedding, TRAINVAL)


def load_fold_train_in_trainval(config: dict[str, Any], embedding: str, fold: int) -> Split:
    """The train posts of one fold with their trainval vectors, i.e. in the same space as test.

    Rows are matched to trainval by `url`, so this does not depend on the row order of trainval.
    """
    trainval = load_trainval(config, embedding)
    train = _load(config, embedding, "train", fold)
    row_of = {url: i for i, url in enumerate(trainval.frame["url"])}
    missing = [url for url in train.frame["url"] if url not in row_of]
    if missing:
        raise ValueError(
            f"{len(missing)} train posts of fold{fold} are not in trainval ({embedding}); rerun script/embed.sh."
        )
    rows = [row_of[url] for url in train.frame["url"]]
    return Split(
        frame=trainval.frame.iloc[rows].reset_index(drop=True),
        texts=[trainval.texts[i] for i in rows],
        X=trainval.X[rows],
    )


def load_test(config: dict[str, Any], embedding: str) -> Split:
    """Test posts in the same space as trainval."""
    return _load(config, embedding, TEST)


def _load(config: dict[str, Any], embedding: str, name: str, fold: int | None = None) -> Split:
    base = resolve(config["paths"]["embeddings_dir"]) / embedding
    stem = base / f"fold{fold}" / name if fold is not None else base / name
    npy, csv = stem.with_suffix(".npy"), stem.with_suffix(".csv")
    for path in (npy, csv):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run script/download_models.sh (phow2v, bi_encoder) and script/embed.sh {embedding}."
            )

    col = config["data"]["segmented_column"]
    df = pd.read_csv(csv)
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not in {csv}. Rerun segment.py, split.py and script/embed.sh.")
    X = np.load(npy)
    if X.ndim != 2 or X.shape[0] != len(df):
        raise ValueError(f"{npy} has shape {X.shape}, expected ({len(df)}, dim) to match {csv.name}.")
    _check_same_posts(config, df, name, fold, csv)

    _, phrases = segmented_stopwords(config)
    texts = strip_segmented_phrases(df[col].fillna("").astype(str).tolist(), phrases)
    return Split(frame=df, texts=texts, X=np.asarray(X, dtype=np.float64))


def _check_same_posts(config: dict[str, Any], df: pd.DataFrame, name: str, fold: int | None, csv: Path) -> None:
    """The CSV copy next to the vectors must still be the split CSV in data/ (not an older split)."""
    if name == TRAINVAL:
        return
    source = f"fold{fold}_{name}" if fold is not None else name
    path = resolve(config["split"]["output_dir"]) / f"{source}.csv"
    if path.exists() and not df["url"].equals(pd.read_csv(path)["url"]):
        raise ValueError(f"{csv} differs from {path} (data was split again). Rerun script/embed.sh.")
