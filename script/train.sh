#!/usr/bin/env bash
# Run the unified baseline pipeline (TF-IDF + TruncatedSVD + L2 + K-Means++ + c-TF-IDF).
set -euo pipefail

# Go to repo root so uv resolves pyproject.toml and relative config paths cleanly
cd "$(dirname "$0")/../.."

# Refresh preprocessed data if not yet generated
if [[ ! -f "src/data/preprocessed.csv" ]]; then
  bash src/pipeline/pipeline.sh
fi

uv run python -m src.pipeline.run_baseline --config config/CONFIG.toml "$@"
