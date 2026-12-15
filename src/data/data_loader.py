"""Posts, texts and vectors of each split, for tuning and testing.

Vectors are read from the embedding branches (src/pipeline/embeddings/, made by script/embed.sh):

    <paths.embeddings_dir>/<branch>/fold{i}/{train,val,test}.{npy,csv}

Each .csv is a copy of the split CSV written together with its .npy, so row i of the .npy is row i
of the .csv. Texts and posts are read from that copy, which keeps them aligned with the vectors.

The test posts are the same in every fold, but each fold has its own test vectors, made with that
fold's fit. So everything of fold i (train, val, test) lives in one vector space, and the model tuned
on fold i is applied to fold i's test vectors as it is, without being refitted:
  - tuning:  load_train_val  -> train (fit) and val (score)
  - testing: load_test       -> test (score)

Texts are the pyvi-segmented column (data.segmented_column) with multi-word stop-phrases removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.pipeline.embeddings.common import segmented_stopwords, strip_segmented_phrases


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


def load_train_val(config: dict[str, Any], embedding: str, fold: int) -> FoldData:
    """Train and val of one fold. Test is not read here, so tuning never sees it."""
    splits = {part: load_split(config, embedding, fold, part) for part in ("train", "val")}
    return FoldData(
        fold=fold,
        embedding=embedding,
        frames={part: sp.frame for part, sp in splits.items()},
        texts={part: sp.texts for part, sp in splits.items()},
        X={part: sp.X for part, sp in splits.items()},
        info={"dim": int(splits["train"].X.shape[1])},
    )


def load_test(config: dict[str, Any], embedding: str, fold: int) -> Split:
    """The test posts with fold i's test vectors (same space as fold i's train and val)."""
    return load_split(config, embedding, fold, "test")


def load_split(config: dict[str, Any], embedding: str, fold: int, part: str) -> Split:
    """One of train, val, test of fold i: posts, texts and vectors."""
    stem = resolve_path(config["paths"]["embeddings_dir"]) / embedding / f"fold{fold}" / part
    npy, csv = stem.with_suffix(".npy"), stem.with_suffix(".csv")
    for path in (npy, csv):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run script/download_models.sh (phow2v, bi_encoder), then "
                f"script/pipeline.sh and script/embed.sh {embedding} (older runs wrote another layout)."
            )

    col = config["data"]["segmented_column"]
    df = pd.read_csv(csv)
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not in {csv}. Rerun segment.py, split.py and script/embed.sh.")
    X = np.load(npy)
    if X.ndim != 2 or X.shape[0] != len(df):
        raise ValueError(f"{npy} has shape {X.shape}, expected ({len(df)}, dim) to match {csv.name}.")
    _check_same_posts(config, df, fold, part, csv)

    _, phrases = segmented_stopwords(config)
    texts = strip_segmented_phrases(df[col].fillna("").astype(str).tolist(), phrases)
    return Split(frame=df, texts=texts, X=np.asarray(X, dtype=np.float64))


def _check_same_posts(config: dict[str, Any], df: pd.DataFrame, fold: int, part: str, csv: Path) -> None:
    """The CSV copy next to the vectors must still be the split CSV in data/ (not an older split)."""
    path = resolve_path(config["split"]["output_dir"]) / f"fold{fold}" / f"{part}.csv"
    if path.exists() and not df["url"].equals(pd.read_csv(path)["url"]):
        raise ValueError(f"{csv} differs from {path} (data was split again). Rerun script/embed.sh.")
