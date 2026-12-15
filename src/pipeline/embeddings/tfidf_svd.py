"""Embedding branch: TF-IDF + TruncatedSVD (LSA) + L2 normalization.

Input:  data.segmented_column of data/foldN/{train,val,test}.csv.
Output: {paths.embeddings_dir}/tfidf_svd/foldN/{train,val,test}.{npy,csv} and info.json
        (vocabulary size, SVD components and explained variance per fold). Each .csv is a copy of the
        split CSV; row i of the .npy is row i of the .csv.

By default transform each split using the frozen baseline from script/train.sh. Explicit
hyperparameter overrides fit a separate pipeline using the feature defaults for omitted options.
    uv run --project config python -m src.pipeline.embeddings.tfidf_svd [--folds 1 2 3] [--min-df 2 ...]
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import joblib
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer

from src.config import resolve_path
from src.pipeline.embeddings.common import (
    SEG_TOKEN_PATTERN,
    add_test_arg,
    fold_names,
    fold_parts,
    load_config_from_argv,
    load_texts,
    output_dir,
    save_info,
    save_split,
    segmented_stopwords,
    strip_segmented_phrases,
)

BRANCH = "tfidf_svd"
MODEL_FILE = "pipeline.joblib"


def model_path(config: dict, fold: str, model_dir: str | Path | None = None) -> Path:
    """Baseline by default, or a separate embedding experiment in model_dir."""
    if model_dir is None:
        return resolve_path(config["paths"]["saved_model_dir"]) / fold / "tf-idf-svd" / "model.joblib"
    return resolve_path(model_dir) / fold / MODEL_FILE


def load_fitted(config: dict, fold: str, model_dir: str | Path | None = None) -> Pipeline:
    """The frozen pipeline fitted on {fold}/train by this branch."""
    path = model_path(config, fold, model_dir)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run script/train.sh first.")
    return joblib.load(path)


def make_tfidf_svd(
    stop_words: list[str],
    stop_phrases: list[str] | None = None,
    ngram_max: int = 2,
    min_df: int = 3,
    max_df: float = 0.85,
    max_features: int | None = 5000,
    sublinear_tf: bool = True,
    n_components: int = 50,
    n_iter: int = 10,
    random_state: int = 42,
) -> Pipeline:
    """strip stop-phrases -> TF-IDF -> TruncatedSVD -> L2 normalize, as one scikit-learn Pipeline.

    n_components must be smaller than the fitted vocabulary (about 600-700 terms per fold with the defaults).
    """
    return Pipeline([
        ("strip", FunctionTransformer(partial(strip_segmented_phrases, phrases=stop_phrases or []))),
        ("tfidf", TfidfVectorizer(
            stop_words=stop_words,
            ngram_range=(1, ngram_max),
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            sublinear_tf=sublinear_tf,
            lowercase=True,
            token_pattern=SEG_TOKEN_PATTERN,
        )),
        ("svd", TruncatedSVD(n_components=n_components, n_iter=n_iter, random_state=random_state)),
        ("l2", Normalizer()),  # always: unit-length vectors, as in every embedding branch
    ])


def pipeline_info(pipe: Pipeline) -> dict:
    return {
        "vocab_size": len(pipe["tfidf"].vocabulary_),
        "svd_components": int(pipe["svd"].n_components),
        "explained_variance_ratio": round(float(pipe["svd"].explained_variance_ratio_.sum()), 4),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TF-IDF + TruncatedSVD embeddings for each fold.")
    p.add_argument("--config", default="config/CONFIG.toml", help="Config file (default: config/CONFIG.toml)")
    p.add_argument("--folds", type=int, nargs="+", help="Folds to run, e.g. --folds 1 3 (default: all)")
    p.add_argument("--output-dir", help="Where to write .npy files (default: {paths.embeddings_dir}/tfidf_svd)")
    p.add_argument("--model-dir", help="Where to save each fold's fitted pipeline (default: paths.tfidf_svd_model_dir)")
    add_test_arg(p)

    h = p.add_argument_group("override the frozen baseline and fit a separate embedding")
    h.add_argument("--ngram-max", type=int)
    h.add_argument("--min-df", type=int)
    h.add_argument("--max-df", type=float)
    h.add_argument("--max-features", type=int, help="Vocabulary cap, 0 = no cap")
    h.add_argument("--sublinear-tf", action=argparse.BooleanOptionalAction)
    h.add_argument("--n-components", type=int)
    h.add_argument("--n-iter", type=int)
    return p.parse_args()


def main():
    config = load_config_from_argv()
    args = parse_args()
    params = {**config["features"]["tfidf"], **config["features"]["svd"]}
    params["ngram_max"] = params.pop("ngram_range")[1]
    overrides = {key: getattr(args, key) for key in params if getattr(args, key) is not None}
    model_dir = None
    if overrides or args.model_dir:
        model_dir = args.model_dir or config["paths"]["tfidf_svd_model_dir"]
        params.update(overrides)
        params["max_features"] = params["max_features"] or None
        stop_words, stop_phrases = segmented_stopwords(config)

    out_dir = output_dir(config, BRANCH, args.output_dir)

    folds_info = {}
    for fold in fold_names(config, args.folds):
        texts = {part: load_texts(config, fold, part) for part in fold_parts(args.test)}
        path = model_path(config, fold, model_dir)
        if model_dir is None:
            pipe = load_fitted(config, fold)
            with path.with_name("meta.json").open(encoding="utf-8") as f:
                fold_params = json.load(f)["params"]
        else:
            pipe = make_tfidf_svd(stop_words, stop_phrases, random_state=config["project"]["random_state"], **params)
            pipe.fit(texts["train"])
            fold_params = params
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, path)
        for part, t in texts.items():
            save_split(config, out_dir, fold, part, pipe.transform(t))
        info = pipeline_info(pipe)
        info["params"] = fold_params
        folds_info[fold] = {f"{part}_posts": len(t) for part, t in texts.items()} | info
        print(f"{fold}: {folds_info[fold]}")

    save_info(out_dir, {"branch": BRANCH, "params": params if model_dir else None,
                        "model_dir": model_dir or config["paths"]["saved_model_dir"], "folds": folds_info})
    print(f"TF-IDF + SVD success! -> {out_dir}")


if __name__ == "__main__":
    main()
