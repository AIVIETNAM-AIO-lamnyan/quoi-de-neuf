"""Evaluate frozen GMM, Agglomerative and KMeans models on each fold's test set."""

import argparse
from itertools import product

import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import load_config, resolve_path
from src.data.data_loader import load_test
from src.pipeline.hyperparam_tuning.objective import SCORE_NAMES, score_split
from src.models import load_frozen, load_frozen_dir
from src.pipeline.embeddings.common import segmented_stopwords


def summarize_test(results: pd.DataFrame) -> pd.DataFrame:
    """Average each normalized score across folds, giving every fold equal weight."""
    means = results.groupby(["model", "embedding"], sort=False)[SCORE_NAMES].mean().reset_index()
    means.columns = ["model_name", "embed_name", *[f"s{i}_mean" for i in range(1, 6)]]
    return means


def evaluate_test(config: dict) -> None:
    """Score all frozen models on their own fold's test vectors without refitting."""
    tuning = config["tuning"]
    words, _ = segmented_stopwords(config)
    pairs = list(product(tuning["models"], tuning["embeddings"]))
    rows = []
    for name, embedding in pairs + [("kmeans", "tfidf_svd")]:
        for fold in tuning["folds"]:
            if name == "kmeans":
                path = resolve_path(config["paths"]["saved_model_dir"]) / f"fold{fold}" / "kmean"
                model, meta = load_frozen_dir(path)
            else:
                model, meta = load_frozen(config, embedding, name, fold)
            test = load_test(config, embedding, fold)
            labels = model.predict(test.X)
            scores = score_split(test.X, labels, test.texts, words, config)
            rows.append({"model": name, "embedding": embedding, "fold": fold,
                         "best_trial": meta["best_trial"], **scores})

    out = resolve_path(tuning["test_results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / "by_fold.csv", index=False)
    summary = summarize_test(results)
    baseline = summary["model_name"] == "kmeans"
    summary.loc[~baseline].to_csv(out / "summary.csv", index=False, float_format="%.8f")
    summary.loc[baseline].to_csv(out / "baseline.csv", index=False, float_format="%.8f")
    print(summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    config = load_config(args.config)
    with threadpool_limits(limits=1):
        evaluate_test(config)


if __name__ == "__main__":
    main()
