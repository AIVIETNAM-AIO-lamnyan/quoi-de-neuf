"""Tune GMM and Agglomerative on precomputed embeddings, and evaluate every frozen pair."""

import argparse
from itertools import product

import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import load_config, resolve_path
from src.data.data_loader import FoldData, load_test, load_train_val
from src.hyperparam_tuning.objective import SCORE_NAMES, score_split
from src.models import REGISTRY, fit_model, frozen_dir, load_frozen, load_frozen_dir, save_frozen
from src.pipeline.embeddings.common import segmented_stopwords


def tune_study(config: dict, data: FoldData, name: str, words: list[str]) -> dict:
    tuning = config["tuning"]
    seed = config["project"]["random_state"]
    space = config["hyperparams"][name]
    identity = {"model": name, "embedding": data.embedding, "fold": data.fold}
    history = []
    best_model = None
    best_score = -1.0

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_model, best_score
        params = REGISTRY[name].suggest_params(trial, space)
        model = fit_model(name, params, data.X["train"], seed)
        labels = model.predict(data.X["val"])
        scores = score_split(data.X["val"], labels, data.texts["val"], words, config)
        if scores["n_clusters"] < tuning["min_val_clusters"]:
            scores["S0"] = 0.0
        history.append({"trial": trial.number, "params": params, "val": scores})
        if scores["S0"] > best_score:
            best_model, best_score = model, scores["S0"]
        return scores["S0"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=tuning["n_trials"])
    folder = resolve_path(tuning["results_dir"]) / name / f"fold{data.fold}"
    folder.mkdir(parents=True, exist_ok=True)
    pd.json_normalize(history).to_csv(folder / f"{data.embedding}.csv", index=False)
    winner = history[study.best_trial.number]
    meta = {
        **identity, "seed": seed, "embedding_info": data.info,
        "best_trial": winner["trial"], "n_trials": len(history),
        "params": winner["params"], "val": winner["val"],
    }
    save_frozen(frozen_dir(config, data.embedding, name, data.fold), best_model, meta)
    print(f"{name} / {data.embedding} / fold{data.fold}: trial {winner['trial']}, S0={best_score:.4f}", flush=True)
    return meta


def tune(config: dict) -> None:
    tuning = config["tuning"]
    words, _ = segmented_stopwords(config)
    rows = []
    for embedding in tuning["embeddings"]:
        for fold in tuning["folds"]:
            data = load_train_val(config, embedding, fold)
            for name in tuning["models"]:
                rows.append(tune_study(config, data, name, words))

    out = resolve_path(tuning["results_dir"])
    summary = pd.json_normalize(rows)
    summary.to_csv(out / "summary.csv", index=False)
    overview = summary.groupby(["model", "embedding"])["val.S0"].mean()
    overview.rename("mean_val_S0").to_csv(out / "embeddings.csv")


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-test", action="store_true", help="Evaluate all pairs after tuning")
    mode.add_argument("--test-only", action="store_true", help="Evaluate existing frozen models without tuning")
    args = parser.parse_args()
    config = load_config(args.config)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        if not args.test_only:
            tune(config)
        if args.evaluate_test or args.test_only:
            evaluate_test(config)


if __name__ == "__main__":
    main()
