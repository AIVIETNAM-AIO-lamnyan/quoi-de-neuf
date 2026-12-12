#!/usr/bin/env bash
# Run the data pipeline: merge daily CSVs, then clean the posts.
# Paths and settings come from config/CONFIG.toml ([paths], [data], [preprocessing]).
set -euo pipefail

# Go to the repo root (one level up from script/)
cd "$(dirname "$0")/.."

# pyproject.toml lives in config/
uv run --project config src/data/concat.py --config config/CONFIG.toml
uv run --project config src/data/preprocess.py --config config/CONFIG.toml
