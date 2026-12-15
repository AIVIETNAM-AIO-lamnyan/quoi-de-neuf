"""Embedding branch: TF-IDF + TruncatedSVD (LSA) + L2 normalization.

Input:  data.segmented_column of foldN_train and foldN_val.
Output: {paths.embeddings_dir}/tfidf_svd/foldN/{train,val}.{npy,csv}, {trainval,test}.{npy,csv} and
        info.json (vocabulary size, SVD components and explained variance per fit). Each .csv is a
        copy of the split CSV; row i of the .npy is row i of the .csv.

For each fold, the pipeline is fitted on foldN_train and applied to foldN_train and foldN_val.
For the test set, it is fitted on trainval (all fold train and val posts) and applied to trainval and
test (skip with --no-test).
Hyperparameters default to [features.tfidf] and [features.svd] in config/CONFIG.toml and can each be
set on the command line (see --help).

    uv run --project config python -m src.pipeline.embeddings.tfidf_svd [--folds 1 2 3] [--min-df 2 ...]
"""

from __future__ import annotations

import argparse
from functools import partial

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer

from src.pipeline.embeddings.common import (
    SEG_TOKEN_PATTERN,
    TRAINVAL,
    add_test_arg,
    load_trainval,
    load_config_from_argv,
    load_texts,
    output_dir,
    save_info,
    save_split,
    segmented_stopwords,
    split_names,
    strip_segmented_phrases,
)

BRANCH = "tfidf_svd"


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
    l2_norm: bool = True,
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
        ("l2", Normalizer() if l2_norm else "passthrough"),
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
    add_test_arg(p)

    h = p.add_argument_group("hyperparameters (defaults from [features.tfidf] / [features.svd])")
    h.add_argument("--ngram-max", type=int, default=tfidf["ngram_range"][1], help="Use n-grams 1..N (default: %(default)s)")
    h.add_argument("--min-df", type=int, default=tfidf["min_df"], help="Min posts a term appears in (default: %(default)s)")
    h.add_argument("--max-df", type=float, default=tfidf["max_df"], help="Max share of posts a term appears in (default: %(default)s)")
    h.add_argument("--max-features", type=int, default=tfidf["max_features"], help="Vocabulary cap, 0 = no cap (default: %(default)s)")
    h.add_argument("--sublinear-tf", action=argparse.BooleanOptionalAction, default=tfidf["sublinear_tf"], help="Use 1 + log(tf) (default: %(default)s)")
    h.add_argument("--n-components", type=int, default=svd["n_components"], help="SVD dimensions (default: %(default)s)")
    h.add_argument("--n-iter", type=int, default=svd.get("n_iter", 10), help="SVD solver iterations (default: %(default)s)")
    h.add_argument("--l2-norm", action=argparse.BooleanOptionalAction, default=svd["l2_normalize"], help="L2-normalize output (default: %(default)s)")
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
        "l2_norm": args.l2_norm,
    }
    out_dir = output_dir(config, BRANCH, args.output_dir)

    folds_info = {}
    pairs = [(n, v, load_texts(config, n)) for n, v in split_names(config, args.folds)]
    if args.test:
        pairs.append((TRAINVAL, "test", load_trainval(config)))
    for train_name, val_name, train in pairs:
        val = load_texts(config, val_name)
        pipe = make_tfidf_svd(stop_words, stop_phrases, random_state=config["project"]["random_state"], **params)
        save_split(config, out_dir, train_name, pipe.fit_transform(train))
        save_split(config, out_dir, val_name, pipe.transform(val))
        info = pipeline_info(pipe)
        folds_info[train_name] = {"train_posts": len(train), "val_posts": len(val), **info}
        print(f"{train_name}: {len(train)} train / {len(val)} val posts, {info}")

    save_info(out_dir, {"branch": BRANCH, "params": params, "folds": folds_info})
    print(f"TF-IDF + SVD success! -> {out_dir}")


if __name__ == "__main__":
    main()
