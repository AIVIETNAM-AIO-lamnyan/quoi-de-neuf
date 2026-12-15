#!/usr/bin/env bash
# Run the data pipeline: clean the posts (input: data/combined.csv), word-segment them, then split them by date.
# Paths and settings come from config/CONFIG.toml ([paths], [data], [preprocessing], [split]).
set -euo pipefail

# Go to the repo root (one level up from script/)
cd "$(dirname "$0")/.."

# pyproject.toml lives in config/
uv run --project config python -m src.data.preprocess --config config/CONFIG.toml
uv run --project config python -m src.data.segment --config config/CONFIG.toml
uv run --project config python -m src.data.split --config config/CONFIG.toml
