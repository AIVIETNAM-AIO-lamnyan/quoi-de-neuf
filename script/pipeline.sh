#!/usr/bin/env bash
# Run the complete experiment, from combined.csv to scores and cluster plots.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  echo "Usage: ./script/pipeline.sh [--strategy vertical|horizontal] (default: vertical)"
}

case "$#:${1:-}" in
  0:) strategy=vertical ;;
  1:--help|1:-h) usage; exit 0 ;;
  2:--strategy) strategy=$2 ;;
  1:--strategy=*) strategy=${1#*=} ;;
  *) usage >&2; exit 2 ;;
esac
if [[ "$strategy" != vertical && "$strategy" != horizontal ]]; then
  usage >&2
  exit 2
fi
if [[ ! -s data/combined.csv ]]; then
  echo "Missing or empty input: data/combined.csv" >&2
  exit 1
fi

echo "[1/8] Sync dependencies"
uv sync --locked --inexact --directory config
echo "[2/8] Prepare pretrained models"
bash script/download_models.sh
echo "[3/8] Prepare data and split ($strategy)"
bash script/data.sh --strategy "$strategy"
echo "[4/8] Tune and freeze TF-IDF + SVD and KMeans"
bash script/train.sh
echo "[5/8] Generate embeddings"
bash script/embed.sh
echo "[6/8] Tune and freeze GMM and Agglomerative"
uv run --project config python -m src.pipeline.hyperparam_tuning.other_tuning
echo "[7/8] Evaluate frozen models on each test set"
uv run --project config python -m src.pipeline.run_test
echo "[8/8] Plot scores and 2D clusters"
uv run --project config python -m src.analyze.plot_score
uv run --project config python -m src.analyze.visual_cluster_2d
echo "Done ($strategy). See results/tuning, results/test and results/figures."
