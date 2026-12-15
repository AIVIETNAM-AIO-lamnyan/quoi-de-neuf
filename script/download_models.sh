#!/usr/bin/env bash
# Download the pre-trained models used by the embedding branches into saved_model/ (not in git).
#   - PhoW2V word-level 100d (phow2v branch), from the Google Drive mirror listed at
#     https://github.com/datquocnguyen/PhoW2V (research/educational use only, no redistribution)
#   - bkai-foundation-models/vietnamese-bi-encoder (bi_encoder branch), from Hugging Face
# Target paths come from features.phow2v.archive and features.bi_encoder.model_dir in the config.
# Models that are already there are skipped.
#
# Usage: script/download_models.sh            (CONFIG=other.toml script/download_models.sh for another config)
set -euo pipefail

PHOW2V_DRIVE_ID="11u9vJTaVBgB7z-eucBqvWJi3bYq4OgIw"   # word2vec_vi_words_100dims.zip
BI_ENCODER_ID="bkai-foundation-models/vietnamese-bi-encoder"

# Go to the repo root (one level up from script/)
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-config/CONFIG.toml}"

# Target paths from the config (pyproject.toml lives in config/)
read -r PHOW2V_ZIP PHOW2V_DIR BI_DIR < <(uv run --project config python -c "
import tomllib
f = tomllib.load(open('$CONFIG', 'rb'))['features']
print(f['phow2v']['archive'], f['phow2v']['vectors_dir'], f['bi_encoder']['model_dir'])
")

echo "=== PhoW2V -> $PHOW2V_ZIP"
if [[ -f "$PHOW2V_ZIP" || -f "$PHOW2V_DIR/vectors.npy" ]]; then
  echo "already there, skipped"
else
  mkdir -p "$(dirname "$PHOW2V_ZIP")"
  # gdown runs in a temporary environment (uvx), so it is not a project dependency
  uvx --from gdown gdown "$PHOW2V_DRIVE_ID" -O "$PHOW2V_ZIP"
fi

echo "=== $BI_ENCODER_ID -> $BI_DIR"
if [[ -f "$BI_DIR/model.safetensors" ]]; then
  echo "already there, skipped"
else
  uv run --project config python -c "
from huggingface_hub import snapshot_download
snapshot_download('$BI_ENCODER_ID', local_dir='$BI_DIR',
                  allow_patterns=['*.json', 'model.safetensors', 'vocab.txt', 'bpe.codes', '1_Pooling/*'])
"
fi

echo "Download success! PhoW2V is converted to vectors.npy + vocab.txt on the first run of the phow2v branch."
