#!/usr/bin/env bash
# Run the data pipeline: merge daily CSVs, clean the posts, word-segment them, then split them by date.
# Paths and settings come from config/CONFIG.toml ([paths], [data], [preprocessing], [split]).
set -euo pipefail

# Go to the repo root (one level up from script/)
cd "$(dirname "$0")/.."

# pyproject.toml lives in config/
uv run --project config src/data/concat.py --config config/CONFIG.toml
uv run --project config src/data/preprocess.py --config config/CONFIG.toml
uv run --project config src/data/segment.py --config config/CONFIG.toml
uv run --project config src/data/split.py --config config/CONFIG.toml
