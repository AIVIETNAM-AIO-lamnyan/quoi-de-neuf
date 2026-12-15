"""Helpers shared by the embedding branches.

- Config loading and path resolution relative to the repository root.
- Split selection (foldN_train / foldN_val, optionally test) and loading of data.segmented_column.
- The test set: fitted on trainval (every fold's train and val posts, in fold order), applied to test.
- Stopwords adapted to segmented text, and removal of multi-word stop-phrases.
- Writing each split's vectors (.npy) next to a copy of its CSV, with the same row order:
    {paths.embeddings_dir}/{branch}/foldN/{train,val}.{csv,npy}
    {paths.embeddings_dir}/{branch}/{trainval,test}.{csv,npy} and info.json
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


REPO_ROOT = Path(__file__).resolve().parents[3]

# One token = a word of letters, either a single word of 2+ letters ("vàng") or a pyvi compound
# ("bóng_đá", "Hà_Nội"). Numbers and tokens with digits are dropped, as in the baseline.
SEG_TOKEN_PATTERN = r"(?u)(?<!\w)(?:[^\W\d_]+(?:_[^\W\d_]+)+|[^\W\d_]{2,})(?!\w)"


def resolve(path: str | Path) -> Path:
    """Relative paths in the config or on the command line are relative to the repo root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | Path = "config/CONFIG.toml") -> dict:
    with open(resolve(path), "rb") as f:
        return tomllib.load(f)


def load_config_from_argv() -> dict:
    """Read only --config from the command line, so the other flags can take their defaults from it."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="config/CONFIG.toml")
    return load_config(pre.parse_known_args()[0].config)


def split_names(config: dict, folds: list[int] | None = None, include_test: bool = False) -> list[tuple[str, str]]:
    """(train, val) file stems per fold, e.g. [("fold1_train", "fold1_val"), ...]; test as ("test", None)."""
    n_folds = len(config["split"]["folds"])
    folds = folds or list(range(1, n_folds + 1))
    for i in folds:
        if not 1 <= i <= n_folds:
            raise SystemExit(f"Fold {i} does not exist (config has {n_folds} folds)")
    pairs = [(f"fold{i}_train", f"fold{i}_val") for i in folds]
    if include_test:
        pairs.append(("test", None))
    return pairs


def load_split(config: dict, name: str) -> pd.DataFrame:
    """One split CSV (data/{name}.csv); trainval is the fold CSVs concatenated in fold order."""
    if name == TRAINVAL:
        return pd.concat([load_split(config, n) for n in trainval_names(config)], ignore_index=True)
    return pd.read_csv(resolve(config["split"]["output_dir"]) / f"{name}.csv")


def load_texts(config: dict, name: str) -> list[str]:
    """Segmented texts of one split CSV (data/{name}.csv)."""
    path = resolve(config["split"]["output_dir"]) / f"{name}.csv"
    col = config["data"]["segmented_column"]
    df = load_split(config, name)
    if col not in df.columns:
        raise SystemExit(f"Column '{col}' not in {path}. Run script/pipeline.sh (it runs src/data/segment.py).")
    return df[col].fillna("").astype(str).tolist()


TRAINVAL = "trainval"  # name of the fit set for the test split (all non-test posts)


def trainval_names(config: dict) -> list[str]:
    """Split files that make up trainval, in order: fold1_train, fold1_val, fold2_train, ..."""
    return [n for pair in split_names(config) for n in pair if n]


def load_trainval(config: dict) -> list[str]:
    """Segmented texts of every fold's train and val posts (the date windows do not overlap)."""
    return load_texts(config, TRAINVAL)


def add_test_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--test", action=argparse.BooleanOptionalAction, default=True,
                        help="Also write trainval.npy and test.npy (default: %(default)s)")


def load_stopwords(stopwords_path: str | Path) -> tuple[list[str], list[str]]:
    """Read a stopword file: one entry per line, "#" starts a comment line.

    Returns (single words, multi-word phrases), lowercased and deduplicated; phrases longest first.
    """
    unigrams: list[str] = []
    phrases: list[str] = []
    seen: set[str] = set()
    with open(stopwords_path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip().lower()
            if not line or line.startswith("#") or line in seen:
                continue
            seen.add(line)
            (phrases if " " in line else unigrams).append(line)
    phrases.sort(key=len, reverse=True)
    return unigrams, phrases


def segmented_stopwords(config: dict) -> tuple[list[str], list[str]]:
    """Stopwords in the form of segmented text.

    Returns (tokens, phrases):
    - tokens: single words plus multi-word entries joined by "_" ("mọi người" -> "mọi_người"),
      lowercased, for the vectorizer's stop_words.
    - phrases: multi-word entries, to strip before tokenizing (pyvi does not always join them).
    English stopwords are added as in the baseline (features.english_stopwords).
    """
    feat = config["features"]
    unigrams, phrases = load_stopwords(resolve(config["paths"]["stopwords_file"]))
    words = set(unigrams)
    if feat.get("english_stopwords", False):
        words |= set(ENGLISH_STOP_WORDS) | set(feat.get("english_stopwords_extra", []))
        words -= set(feat.get("english_stopwords_exclude", []))
    phrases = sorted(phrases, key=len, reverse=True)
    tokens = words | {p.replace(" ", "_") for p in phrases}
    return sorted(tokens), phrases


def strip_segmented_phrases(texts: list[str], phrases: list[str]) -> list[str]:
    """Remove multi-word stop-phrases whether pyvi joined their syllables ("mọi_người") or not ("mọi người")."""
    if not phrases:
        return list(texts)
    alternatives = "|".join(r"[ _]".join(re.escape(s) for s in p.split()) for p in phrases)
    pattern = re.compile(rf"(?<![\w])(?:{alternatives})(?![\w])", flags=re.IGNORECASE)
    return [re.sub(r"\s+", " ", pattern.sub(" ", t)).strip() for t in texts]


def output_dir(config: dict, branch: str, override: str | None = None) -> Path:
    path = resolve(override) if override else resolve(config["paths"]["embeddings_dir"]) / branch
    path.mkdir(parents=True, exist_ok=True)
    return path


def split_path(out_dir: Path, name: str) -> Path:
    """Output path without extension: foldN_train -> foldN/train, foldN_val -> foldN/val, test -> test."""
    m = re.fullmatch(r"(fold\d+)_(train|val)", name)
    return out_dir / m[1] / m[2] if m else out_dir / name


def save_split(config: dict, out_dir: Path, name: str, x: np.ndarray) -> None:
    """Write the vectors (row i = post i) and a copy of the split CSV with the same rows."""
    df = load_split(config, name)
    if len(df) != len(x):
        raise ValueError(f"{name}: {len(x)} vectors for {len(df)} rows")
    path = split_path(out_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), x.astype(np.float32))
    df.to_csv(path.with_suffix(".csv"), index=False)


def save_info(out_dir: Path, info: dict) -> None:
    with open(out_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
