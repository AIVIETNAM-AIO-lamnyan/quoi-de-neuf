"""Embedding branch: bkai-foundation-models/vietnamese-bi-encoder (PhoBERT-base-v2 sentence-transformer).

Input:  data.segmented_column of foldN_train, foldN_val and test (the model expects word-segmented text).
        Stopwords and punctuation are not removed.
Output: {paths.embeddings_dir}/bi_encoder/foldN/{train,val}.{npy,csv}, {trainval,test}.{npy,csv}
        (768 dimensions, L2-normalized; each .csv is a copy of the split CSV) and
        info.json (posts and posts longer than 256 tokens, per split).

The model is pre-trained and has no fitting step and no hyperparameters. Inputs are limited to 256
tokens (PhoBERT's maximum); longer posts are truncated. trainval.npy stacks every fold's train and val
vectors in fold order (skip trainval and test with --no-test). Each run encodes the selected splits and
overwrites their .npy files. Model location, batch size and device come from [features.bi_encoder]
in config/CONFIG.toml; batch size and device can also be set on the command line.

    uv run --project config python -m src.pipeline.embeddings.bi_encoder [--folds 1 2 3] [--device cpu]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.pipeline.embeddings.common import (
    TRAINVAL,
    add_test_arg,
    load_config_from_argv,
    load_texts,
    output_dir,
    resolve,
    save_info,
    save_split,
    split_names,
    trainval_names,
)

BRANCH = "bi_encoder"
HUB_ID = "bkai-foundation-models/vietnamese-bi-encoder"
MAX_SEQ_LENGTH = 256  # PhoBERT's position limit


def pick_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BiEncoderEmbedding:
    def __init__(self, model_dir: str | Path, batch_size: int = 32, device: str = "auto"):
        from sentence_transformers import SentenceTransformer

        model_dir = Path(model_dir)
        if not (model_dir / "model.safetensors").exists():
            raise SystemExit(f"Model not found in {model_dir}. Download it with: script/download_models.sh")
        self.device = pick_device(device)
        self.model = SentenceTransformer(str(model_dir), device=self.device)
        self.model.max_seq_length = MAX_SEQ_LENGTH
        self.batch_size = batch_size

    def fit(self, texts: list[str]) -> BiEncoderEmbedding:
        return self  # pre-trained, nothing to learn

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

    def n_truncated(self, texts: list[str]) -> int:
        """Posts longer than MAX_SEQ_LENGTH tokens (the end of these posts is cut off)."""
        lengths = [len(ids) for ids in self.model.tokenizer(texts, add_special_tokens=True)["input_ids"]]
        return sum(n > MAX_SEQ_LENGTH for n in lengths)


def parse_args(config: dict) -> argparse.Namespace:
    cfg = config["features"]["bi_encoder"]
    p = argparse.ArgumentParser(description="vietnamese-bi-encoder embeddings for each split (no hyperparameters).")
    p.add_argument("--config", default="config/CONFIG.toml", help="Config file (default: config/CONFIG.toml)")
    p.add_argument("--folds", type=int, nargs="+", help="Folds to run, e.g. --folds 1 3 (default: all)")
    p.add_argument("--output-dir", help="Where to write .npy files (default: {paths.embeddings_dir}/bi_encoder)")
    add_test_arg(p)

    r = p.add_argument_group("run options (speed only, the vectors do not change)")
    r.add_argument("--batch-size", type=int, default=cfg["batch_size"], help="Posts per batch (default: %(default)s)")
    r.add_argument("--device", default=cfg["device"], help="auto, cpu, mps or cuda (default: %(default)s)")
    return p.parse_args()


def main():
    config = load_config_from_argv()
    args = parse_args(config)
    cfg = config["features"]["bi_encoder"]
    out_dir = output_dir(config, BRANCH, args.output_dir)

    emb = BiEncoderEmbedding(resolve(cfg["model_dir"]), args.batch_size, args.device)
    print(f"Loaded {cfg['model_dir']} on {emb.device}")

    names = [n for pair in split_names(config, args.folds) for n in pair if n]
    if args.test:
        names = list(dict.fromkeys(names + trainval_names(config) + ["test"]))
    splits_info, vectors = {}, {}
    for name in names:
        texts = load_texts(config, name)
        start = time.time()
        vectors[name] = emb.transform(texts)
        save_split(config, out_dir, name, vectors[name])
        splits_info[name] = {"posts": len(texts), "truncated_posts": emb.n_truncated(texts)}
        print(f"{name}: {len(texts)} posts in {time.time() - start:.0f}s, {splits_info[name]['truncated_posts']} truncated")
    if args.test:  # each post is encoded on its own, so trainval is the fold vectors stacked
        parts = trainval_names(config)
        save_split(config, out_dir, TRAINVAL, np.vstack([vectors[n] for n in parts]))
        splits_info[TRAINVAL] = {k: sum(splits_info[n][k] for n in parts) for k in ("posts", "truncated_posts")}

    save_info(out_dir, {"branch": BRANCH, "model": HUB_ID, "dim": emb.model.get_embedding_dimension(),
                        "max_seq_length": MAX_SEQ_LENGTH, "normalized": True,
                        "splits": splits_info})
    print(f"Bi-encoder success! -> {out_dir}")


if __name__ == "__main__":
    main()
