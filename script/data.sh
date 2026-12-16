#!/usr/bin/env bash
# Run the data pipeline: clean the posts (input: data/combined.csv), word-segment them, then split them by date.
# Paths and settings come from config/CONFIG.toml ([paths], [data], [preprocessing], [split]).
# Pass --strategy horizontal to split within each day. The default is vertical.
set -euo pipefail

# Go to the repo root (one level up from script/)
cd "$(dirname "$0")/.."

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: ./script/data.sh [--strategy vertical|horizontal] (default: vertical)"
  echo "Clean data/combined.csv, segment Vietnamese text and split the three folds."
  exit 0
fi

# pyproject.toml lives in config/
uv run --project config python -m src.data.preprocess --config config/CONFIG.toml
uv run --project config python -m src.data.segment --config config/CONFIG.toml
uv run --project config python -m src.data.split --config config/CONFIG.toml "$@"
