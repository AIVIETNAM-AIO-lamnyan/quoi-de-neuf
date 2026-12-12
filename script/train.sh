#!/usr/bin/env bash
# Run the unified baseline pipeline (TF-IDF + TruncatedSVD + L2 + K-Means++ + c-TF-IDF).
# Extra arguments are passed to run_baseline, e.g. script/train.sh --k 8
set -euo pipefail

# Go to the repo root (one level up from script/)
cd "$(dirname "$0")/.."

# Generate preprocessed data if not yet there (data/ is not in git)
if [[ ! -f "data/preprocessed.csv" ]]; then
  bash script/pipeline.sh
fi

# pyproject.toml lives in config/
uv run --project config python -m src.pipeline.run_baseline --config config/CONFIG.toml "$@"
