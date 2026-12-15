#!/usr/bin/env bash
# Run the embedding branches (src/pipeline/embeddings/) for every fold and the test set.
# Each branch writes data/embeddings/<branch>/fold{1,2,3}/{train,val,test}.{npy,csv} and info.json
# (each .csv is the split CSV, same row order as the .npy; test vectors use that fold's fit).
#
# Usage: script/embed.sh [BRANCH ...] [-- OPTIONS]
#   BRANCH   tfidf_svd, phow2v, bi_encoder (default: all three, in this order)
#   OPTIONS  passed to every selected branch; see --help of each branch
#
# Examples:
#   script/embed.sh                                   # all branches, all folds
#   script/embed.sh phow2v bi_encoder                 # two branches
#   script/embed.sh -- --folds 1 3                    # all branches, folds 1 and 3 (and test)
#   script/embed.sh -- --no-test                      # folds only
#   script/embed.sh tfidf_svd -- --min-df 2 --n-components 100
set -euo pipefail

ALL_BRANCHES=(tfidf_svd phow2v bi_encoder)

# Go to the repo root (one level up from script/)
cd "$(dirname "$0")/.."

# Split arguments into branch names (before --) and options (after --)
branches=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  if [[ " ${ALL_BRANCHES[*]} " != *" $1 "* ]]; then
    echo "Unknown branch '$1' (choose from: ${ALL_BRANCHES[*]})" >&2
    exit 1
  fi
  branches+=("$1")
  shift
done
[[ $# -gt 0 ]] && shift   # drop the --
[[ ${#branches[@]} -eq 0 ]] && branches=("${ALL_BRANCHES[@]}")

# Generate the split CSVs if not yet there (data/ is not in git)
if [[ ! -f "data/fold1/train.csv" ]]; then
  bash script/pipeline.sh
fi

# pyproject.toml lives in config/
for branch in "${branches[@]}"; do
  echo "=== $branch"
  uv run --project config python -m "src.pipeline.embeddings.$branch" --config config/CONFIG.toml "$@"
done
