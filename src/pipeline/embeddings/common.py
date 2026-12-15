"""Helpers shared by the embedding branches.

- Config loading and path resolution relative to the repository root.
- Fold selection and loading of data.segmented_column for each fold's train, val and test split.
  The test posts are the same for every fold; each fold writes its own test vectors (made with that
  fold's fit), so a model trained on a fold is applied to test vectors in the same space.
- Stopwords adapted to segmented text, and removal of multi-word stop-phrases.
- Writing each split's vectors (.npy) next to a copy of its CSV, with the same row order:
    {paths.embeddings_dir}/{branch}/foldN/{train,val,test}.{csv,npy} and {branch}/info.json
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


def fold_names(config: dict, folds: list[int] | None = None) -> list[str]:
    """Selected folds, e.g. ["fold1", "fold2", "fold3"]."""
    n_folds = len(config["split"]["folds"])
    folds = folds or list(range(1, n_folds + 1))
    for i in folds:
        if not 1 <= i <= n_folds:
            raise SystemExit(f"Fold {i} does not exist (config has {n_folds} folds)")
    return [f"fold{i}" for i in folds]


def fold_parts(with_test: bool) -> list[str]:
    """Splits written per fold: train and val, plus test unless --no-test."""
    return ["train", "val", "test"] if with_test else ["train", "val"]


def load_split(config: dict, fold: str, part: str) -> pd.DataFrame:
    """The split CSV from split.py: data/{fold}_{part}.csv, or data/test.csv for part "test"."""
    name = "test" if part == "test" else f"{fold}_{part}"
    return pd.read_csv(resolve(config["split"]["output_dir"]) / f"{name}.csv")


def load_texts(config: dict, fold: str, part: str) -> list[str]:
    """Segmented texts (data.segmented_column) of one split."""
    col = config["data"]["segmented_column"]
    df = load_split(config, fold, part)
    if col not in df.columns:
        raise SystemExit(f"Column '{col}' not in the {part} CSV. Run script/pipeline.sh (it runs src/data/segment.py).")
    return df[col].fillna("").astype(str).tolist()


def add_test_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--test", action=argparse.BooleanOptionalAction, default=True,
                        help="Also write foldN/test.npy for each fold (default: %(default)s)")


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


def save_split(config: dict, out_dir: Path, fold: str, part: str, x: np.ndarray) -> None:
    """Write {out_dir}/{fold}/{part}.npy (row i = post i) and a copy of the split CSV with the same rows."""
    df = load_split(config, fold, part)
    if len(df) != len(x):
        raise ValueError(f"{fold}/{part}: {len(x)} vectors for {len(df)} rows")
    path = out_dir / fold / part
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), x.astype(np.float32))
    df.to_csv(path.with_suffix(".csv"), index=False)


def save_info(out_dir: Path, info: dict) -> None:
    with open(out_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
