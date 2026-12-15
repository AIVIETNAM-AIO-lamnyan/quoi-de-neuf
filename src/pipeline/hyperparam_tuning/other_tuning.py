"""Tune GMM and Agglomerative on precomputed embeddings."""

import argparse

import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import load_config, resolve_path
from src.data.data_loader import FoldData, load_train_val
from src.pipeline.hyperparam_tuning.objective import score_split
from src.models import REGISTRY, fit_model, frozen_dir, save_frozen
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    config = load_config(args.config)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        tune(config)


if __name__ == "__main__":
    main()
