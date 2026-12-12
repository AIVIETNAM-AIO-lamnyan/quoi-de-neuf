#!/usr/bin/env bash
# Run the data pipeline: merge daily CSVs, then clean the posts.
set -euo pipefail

# Go to the repo root (two levels up from this script) so uv finds pyproject.toml
cd "$(dirname "$0")/../.."

uv run src/data/concat.py
uv run src/data/preprocess.py
