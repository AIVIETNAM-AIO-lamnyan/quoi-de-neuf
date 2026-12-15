"""Embedding branch: TF-IDF + TruncatedSVD (LSA) + L2 normalization.

Input:  data.segmented_column of data/foldN/{train,val,test}.csv.
Output: {paths.embeddings_dir}/tfidf_svd/foldN/{train,val,test}.{npy,csv} and info.json
        (vocabulary size, SVD components and explained variance per fold). Each .csv is a copy of the
        split CSV; row i of the .npy is row i of the .csv.
        {paths.tfidf_svd_model_dir}/foldN/pipeline.joblib: the fitted pipeline of each fold, frozen.
        Its TF-IDF weights the PhoW2V branch (features.phow2v.weighting = "tfidf").

For each fold, the pipeline is fitted on foldN_train and applied to foldN_train, foldN_val and test
(skip test with --no-test).
The output is always L2-normalized (not a hyperparameter), like the other branches: before it, a vector's
length is the share of the post that the SVD components explain, so without it poorly explained posts
would cluster together by length rather than by content. Posts with no word in the vocabulary stay zero.
Hyperparameters default to [features.tfidf] and [features.svd] in config/CONFIG.toml and can each be
set on the command line (see --help).

    uv run --project config python -m src.pipeline.embeddings.tfidf_svd [--folds 1 2 3] [--min-df 2 ...]
"""

from __future__ import annotations

import argparse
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
    """Where the fitted pipeline of one fold is saved: {paths.tfidf_svd_model_dir}/{fold}/pipeline.joblib."""
    return resolve_path(model_dir or config["paths"]["tfidf_svd_model_dir"]) / fold / MODEL_FILE


def load_fitted(config: dict, fold: str, model_dir: str | Path | None = None) -> Pipeline:
    """The frozen pipeline fitted on {fold}/train by this branch."""
    path = model_path(config, fold, model_dir)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the tfidf_svd branch first: script/embed.sh tfidf_svd")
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


def parse_args(config: dict) -> argparse.Namespace:
    tfidf, svd = config["features"]["tfidf"], config["features"]["svd"]
    p = argparse.ArgumentParser(description="TF-IDF + TruncatedSVD embeddings for each fold.")
    p.add_argument("--config", default="config/CONFIG.toml", help="Config file (default: config/CONFIG.toml)")
    p.add_argument("--folds", type=int, nargs="+", help="Folds to run, e.g. --folds 1 3 (default: all)")
    p.add_argument("--output-dir", help="Where to write .npy files (default: {paths.embeddings_dir}/tfidf_svd)")
    p.add_argument("--model-dir", help="Where to save each fold's fitted pipeline (default: paths.tfidf_svd_model_dir)")
    add_test_arg(p)

    h = p.add_argument_group("hyperparameters (defaults from [features.tfidf] / [features.svd])")
    h.add_argument("--ngram-max", type=int, default=tfidf["ngram_range"][1], help="Use n-grams 1..N (default: %(default)s)")
    h.add_argument("--min-df", type=int, default=tfidf["min_df"], help="Min posts a term appears in (default: %(default)s)")
    h.add_argument("--max-df", type=float, default=tfidf["max_df"], help="Max share of posts a term appears in (default: %(default)s)")
    h.add_argument("--max-features", type=int, default=tfidf["max_features"], help="Vocabulary cap, 0 = no cap (default: %(default)s)")
    h.add_argument("--sublinear-tf", action=argparse.BooleanOptionalAction, default=tfidf["sublinear_tf"], help="Use 1 + log(tf) (default: %(default)s)")
    h.add_argument("--n-components", type=int, default=svd["n_components"], help="SVD dimensions (default: %(default)s)")
    h.add_argument("--n-iter", type=int, default=svd.get("n_iter", 10), help="SVD solver iterations (default: %(default)s)")
    return p.parse_args()


def main():
    config = load_config_from_argv()
    args = parse_args(config)

    stop_words, stop_phrases = segmented_stopwords(config)
    params = {
        "ngram_max": args.ngram_max,
        "min_df": args.min_df,
        "max_df": args.max_df,
        "max_features": args.max_features or None,
        "sublinear_tf": args.sublinear_tf,
        "n_components": args.n_components,
        "n_iter": args.n_iter,
    }
    out_dir = output_dir(config, BRANCH, args.output_dir)

    folds_info = {}
    for fold in fold_names(config, args.folds):
        texts = {part: load_texts(config, fold, part) for part in fold_parts(args.test)}
        pipe = make_tfidf_svd(stop_words, stop_phrases, random_state=config["project"]["random_state"], **params)
        pipe.fit(texts["train"])
        for part, t in texts.items():
            save_split(config, out_dir, fold, part, pipe.transform(t))
        path = model_path(config, fold, args.model_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, path)
        info = pipeline_info(pipe)
        folds_info[fold] = {f"{part}_posts": len(t) for part, t in texts.items()} | info
        print(f"{fold}: {folds_info[fold]}")

    model_dir = args.model_dir or config["paths"]["tfidf_svd_model_dir"]
    save_info(out_dir, {"branch": BRANCH, "params": params, "model_dir": str(model_dir), "folds": folds_info})
    print(f"TF-IDF + SVD success! -> {out_dir}")


if __name__ == "__main__":
    main()
