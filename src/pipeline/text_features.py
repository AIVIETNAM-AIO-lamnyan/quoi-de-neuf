from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

TOKEN_PATTERN = r"(?u)\b[^\W\d_]{2,}\b"


def load_stopwords(stopwords_path: str | Path) -> tuple[list[str], list[str]]:
    """Load unigram stopwords and multi-word stop-phrases from a text file."""
    unigrams: list[str] = []
    phrases: list[str] = []
    seen: set[str] = set()

    with open(stopwords_path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip().lower()
            if not line or line.startswith("#") or line in seen:
                continue
            seen.add(line)
            if " " in line:
                phrases.append(line)
            else:
                unigrams.append(line)

    phrases.sort(key=len, reverse=True)
    return unigrams, phrases


def strip_stop_phrases(texts: Iterable[str], phrases: list[str]) -> list[str]:
    """Remove multi-word stop-phrases while preserving word boundaries."""
    if not phrases:
        return [str(t) for t in texts]

    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(p) for p in phrases) + r")(?!\w)",
        flags=re.IGNORECASE,
    )
    cleaned: list[str] = []
    for text in texts:
        t = pattern.sub(" ", str(text))
        cleaned.append(re.sub(r"\s+", " ", t).strip())
    return cleaned


def build_tfidf_svd_features(
    texts: list[str],
    stop_words: list[str],
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    max_df: float = 0.85,
    max_features: int = 5000,
    sublinear_tf: bool = True,
    lowercase: bool = True,
    svd_components: int = 50,
    svd_n_iter: int = 10,
    l2_normalize: bool = True,
    random_state: int = 42,
) -> dict:
    """Vectorize texts with TF-IDF and reduce dimensionality with TruncatedSVD."""
    vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        lowercase=lowercase,
        token_pattern=TOKEN_PATTERN,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)

    max_valid_components = max(1, min(svd_components, tfidf_matrix.shape[1] - 1))
    svd = TruncatedSVD(
        n_components=max_valid_components,
        n_iter=svd_n_iter,
        random_state=random_state,
    )
    reduced = svd.fit_transform(tfidf_matrix)

    normalizer = Normalizer(norm="l2") if l2_normalize else None
    features = normalizer.fit_transform(reduced) if normalizer is not None else reduced

    return {
        "features": np.asarray(features, dtype=np.float64),
        "tfidf_matrix": tfidf_matrix,
        "vectorizer": vectorizer,
        "svd": svd,
        "normalizer": normalizer,
        "vocab_size": int(len(vectorizer.get_feature_names_out())),
        "svd_components": int(max_valid_components),
        "explained_variance_ratio": float(np.sum(svd.explained_variance_ratio_)),
    }
