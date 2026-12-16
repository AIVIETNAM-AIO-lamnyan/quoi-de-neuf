"""Jointly tune TF-IDF, SVD and K-Means on each temporal fold."""

import argparse

import optuna
from threadpoolctl import threadpool_limits

from src.config import load_config, resolve_path
from src.pipeline.hyperparam_tuning.objective import score_split
from src.models import fit_model, kmeans, save_frozen
from src.pipeline.embeddings import tfidf_svd
from src.pipeline.embeddings.common import (
    fold_names,
    load_texts,
    segmented_stopwords,
    strip_segmented_phrases,
)


def suggest_embedding(trial: optuna.Trial, space: dict) -> dict:
    return {
        "ngram_max": trial.suggest_int("ngram_max", *space["ngram_max"]),
        "min_df": trial.suggest_int("min_df", *space["min_df"]),
        "max_df": trial.suggest_float("max_df", *space["max_df"]),
        "max_features": trial.suggest_categorical("max_features", space["max_features"]),
        "sublinear_tf": trial.suggest_categorical("sublinear_tf", space["sublinear_tf"]),
        "n_components": trial.suggest_int("n_components", *space["n_components"], log=True),
        "n_iter": space["n_iter"],
    }


def tune_fold(config: dict, fold: str, n_trials: int) -> optuna.Study:
    seed = config["project"]["random_state"]
    space = config["hyperparams"]
    train = load_texts(config, fold, "train")
    val = load_texts(config, fold, "val")
    words, phrases = segmented_stopwords(config)
    topic_texts = strip_segmented_phrases(val, phrases)
    best = None
    best_score = 0.0

    def objective(trial: optuna.Trial) -> float:
        nonlocal best, best_score
        embedding_params = suggest_embedding(trial, space[tfidf_svd.BRANCH])
        model_params = kmeans.suggest_params(trial, space[kmeans.NAME])
        pipe = tfidf_svd.make_tfidf_svd(words, phrases, random_state=seed, **embedding_params)
        try:
            X_train = pipe.fit_transform(train)
        except ValueError as exc:
            # A high min_df can leave fewer terms than the sampled SVD dimension.
            if "n_components" in str(exc) or "After pruning" in str(exc):
                raise optuna.TrialPruned(str(exc)) from exc
            raise
        model = fit_model(kmeans.NAME, model_params, X_train, seed)
        X_val = pipe.transform(val)
        labels = model.predict(X_val)
        if len(set(labels)) < config["tuning"]["min_val_clusters"]:
            return 0.0
        scores = score_split(X_val, labels, topic_texts, words, config)
        if scores["S0"] > best_score:
            best_score = scores["S0"]
            best = pipe, model, embedding_params, model_params, scores
        return scores["S0"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    # Small fold matrices run faster without BLAS/OpenMP thread contention.
    with threadpool_limits(limits=1):
        study.optimize(objective, n_trials=n_trials)
    if best is None:
        raise RuntimeError(f"{fold}: no valid baseline trial. Check the search space and validation split.")

    pipe, model, embedding_params, model_params, scores = best
    out = resolve_path(config["paths"]["saved_model_dir"]) / fold
    meta = {
        "fold": int(fold.removeprefix("fold")),
        "seed": seed,
        "embedding": tfidf_svd.BRANCH,
        "embedding_info": {"dim": model.n_features_in_, **tfidf_svd.pipeline_info(pipe)},
        "best_trial": study.best_trial.number,
        "n_trials": n_trials,
        "val": scores,
    }
    save_frozen(tfidf_svd.model_path(config, fold).parent, pipe, {**meta, "params": embedding_params})
    save_frozen(out / "kmean", model, {
        **meta, "model": kmeans.NAME, "params": model_params, "train_inertia": model.inertia_,
    })
    print(f"{fold}: k={model.n_clusters}, S0={best_score:.4f} -> {out}")
    return study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--n-trials", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    tuning = config["tuning"]
    n_trials = tuning["n_trials"] if args.n_trials is None else args.n_trials
    if n_trials < 1:
        parser.error("--n-trials must be positive")
    for fold in fold_names(config, args.folds or tuning["folds"]):
        tune_fold(config, fold, n_trials)


if __name__ == "__main__":
    main()
