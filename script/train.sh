#!/usr/bin/env bash
# Tune each baseline fold, e.g. script/train.sh --folds 1 --n-trials 5
set -euo pipefail

# Go to the repo root (one level up from script/)
cd "$(dirname "$0")/.."

# Generate preprocessed data if not yet there (data/ is not in git)
if [[ ! -f "data/fold1/train.csv" ]]; then
  bash script/pipeline.sh
fi

# pyproject.toml lives in config/
uv run --project config python -m src.pipeline.hyperparam_tuning.baseline --config config/CONFIG.toml "$@"
