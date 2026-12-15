"""Embedding branch: PhoW2V word vectors pooled into one vector per post.

PhoW2V (Nguyen et al., Findings of EMNLP 2020): word-level word2vec vectors (100 dimensions) trained on
20 GB of word-segmented, tone-normalized Vietnamese text. The vocabulary is cased ("Hà_Nội").

Input:  data.segmented_column of foldN_train and foldN_val, and the PhoW2V download
        (features.phow2v.archive). If {features.phow2v.vectors_dir}/vectors.npy does not exist, the word2vec
        text file is first converted to vectors.npy + vocab.txt, which are memory-mapped when loaded.
Output: {paths.embeddings_dir}/phow2v/foldN/{train,val}.{npy,csv}, {trainval,test}.{npy,csv} and info.json
        (share of tokens with a vector and number of posts without any vector, per split).

Each post vector is a weighted mean of its word vectors (weighting: tfidf, sif or mean), optionally
followed by removal of the first singular vector (remove_pc), then L2-normalized. Word statistics
(document frequency, idf, word probability) come from foldN_train only. For the test set, they come
from trainval (all fold train and val posts); skip with --no-test.
Hyperparameters default to [features.phow2v] in config/CONFIG.toml and can each be set on the command
line (see --help).

    uv run --project config python -m src.pipeline.embeddings.phow2v [--folds 1 2 3] [--weighting sif ...]
"""

from __future__ import annotations

import argparse
import io
import math
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from src.pipeline.embeddings.common import (
    SEG_TOKEN_PATTERN,
    TRAINVAL,
    add_test_arg,
    load_trainval,
    load_config_from_argv,
    load_texts,
    output_dir,
    resolve,
    save_info,
    save_split,
    segmented_stopwords,
    split_names,
    strip_segmented_phrases,
)

BRANCH = "phow2v"
WEIGHTINGS = ("tfidf", "sif", "mean")


def _pretokenized(doc: list[str]) -> list[str]:
    """CountVectorizer analyzer for documents that are already token lists."""
    return doc


class PhoW2VVectors:
    """Word -> vector lookup over the converted PhoW2V files."""

    def __init__(self, vectors_dir: str | Path):
        vectors_dir = Path(vectors_dir)
        self.matrix = np.load(vectors_dir / "vectors.npy", mmap_mode="r")
        with open(vectors_dir / "vocab.txt", encoding="utf-8") as f:
            self.index = {w.rstrip("\n"): i for i, w in enumerate(f)}
        self.dim = self.matrix.shape[1]
        self._cache: dict[str, np.ndarray | None] = {}

    def _lookup(self, word: str) -> np.ndarray | None:
        """Tries the token, then Title_Case ("hà_nội" -> "Hà_Nội"), then UPPER."""
        for form in (word, "_".join(s.capitalize() for s in word.split("_")), word.upper()):
            i = self.index.get(form)
            if i is not None:
                return np.asarray(self.matrix[i], dtype=np.float32)
        return None

    def get(self, word: str) -> np.ndarray | None:
        """Vector for a lowercased token. A pyvi compound missing from PhoW2V ("con_gái": its segmenter split
        it differently) falls back to the mean of its syllables' vectors."""
        if word not in self._cache:
            vec = self._lookup(word)
            if vec is None and "_" in word:
                parts = [v for v in map(self._lookup, word.split("_")) if v is not None]
                vec = np.mean(parts, axis=0) if parts else None
            self._cache[word] = vec
        return self._cache[word]

    @staticmethod
    def prepare(archive: str | Path, vectors_dir: str | Path) -> None:
        """Convert the word2vec text file (inside a .zip, or plain .txt) to vectors.npy + vocab.txt."""
        archive, vectors_dir = Path(archive), Path(vectors_dir)
        if not archive.exists():
            raise SystemExit(f"{archive} not found. Download it with: script/download_models.sh")
        vectors_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        print(f"Converting {archive.name} (one-time, a few minutes)...")

        if archive.suffix == ".zip":
            zf = zipfile.ZipFile(archive)
            raw = zf.open(next(n for n in zf.namelist() if n.endswith(".txt")))
        else:
            raw = open(archive, "rb")
        with io.TextIOWrapper(raw, encoding="utf-8", errors="replace") as f:
            n_words, dim = map(int, f.readline().split())
            matrix = np.lib.format.open_memmap(
                vectors_dir / "vectors.tmp.npy", mode="w+", dtype=np.float32, shape=(n_words, dim)
            )
            words, seen = [], set()
            for line in f:
                parts = line.rstrip().split(" ")
                if len(parts) != dim + 1 or parts[0] in seen:
                    continue  # malformed line or duplicate word
                matrix[len(words)] = np.asarray(parts[1:], dtype=np.float32)
                words.append(parts[0])
                seen.add(parts[0])

        # Copy the rows actually filled, then swap in the final file
        final = np.lib.format.open_memmap(
            vectors_dir / "vectors.npy", mode="w+", dtype=np.float32, shape=(len(words), dim)
        )
        final[:] = matrix[: len(words)]
        final.flush()
        del matrix, final
        (vectors_dir / "vectors.tmp.npy").unlink()
        with open(vectors_dir / "vocab.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(words) + "\n")
        print(f"Converted {len(words)} words x {dim} dims in {time.time() - start:.0f}s -> {vectors_dir}")


class PhoW2VEmbedding:
    """Weighted mean of PhoW2V vectors over a post's tokens.

    weighting:
      "tfidf": each token occurrence weighs idf(w) (so a word weighs tf * idf). Words unseen in train get the max idf.
      "sif":   a / (a + p(w)), p(w) = word frequency in train (Arora et al., 2017). Unseen words get weight 1.
      "mean":  every token weighs 1.
    Stopwords and words in more than max_df of train posts get weight 0. Tokens without a vector are skipped.
    remove_pc: remove the first singular vector of the train post vectors from every post vector
      (the SIF post-processing step; uncentered, as in Arora et al.'s reference code).
    """

    def __init__(
        self,
        vectors: PhoW2VVectors,
        stop_words: list[str],
        stop_phrases: list[str] | None = None,
        weighting: str = "tfidf",
        sif_a: float = 1e-3,
        max_df: float = 0.85,
        remove_pc: bool = False,
        random_state: int = 42,
    ):
        if weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {weighting!r}")
        self.vectors = vectors
        self.stop_words = set(stop_words)
        self.stop_phrases = stop_phrases or []
        self.weighting = weighting
        self.sif_a = sif_a
        self.max_df = max_df
        self.remove_pc = remove_pc
        self.random_state = random_state
        self.token_re = re.compile(SEG_TOKEN_PATTERN)

    def tokenize(self, texts: list[str]) -> list[list[str]]:
        texts = strip_segmented_phrases(texts, self.stop_phrases)
        return [[t for t in self.token_re.findall(text.lower()) if t not in self.stop_words] for text in texts]

    def fit(self, texts: list[str]) -> PhoW2VEmbedding:
        docs = self.tokenize(texts)
        n = len(docs)
        counts = CountVectorizer(analyzer=_pretokenized)
        x_counts = counts.fit_transform(docs)  # posts x words
        words = counts.get_feature_names_out()
        df = np.asarray((x_counts > 0).sum(axis=0)).ravel()
        tf = np.asarray(x_counts.sum(axis=0)).ravel()

        # Smoothed idf: ln((1 + n) / (1 + df)) + 1. Unseen words get the idf of df = 0
        self.idf = dict(zip(words, TfidfTransformer().fit(x_counts).idf_))
        self.unseen_idf = math.log(1 + n) + 1
        self.prob = dict(zip(words, tf / tf.sum()))
        self.too_common = set(words[df / n > self.max_df])

        self.pc = None
        if self.remove_pc:
            svd = TruncatedSVD(n_components=1, n_iter=7, random_state=self.random_state)
            self.pc = svd.fit(self._pool(docs)).components_[0]
        return self

    def _weight(self, word: str) -> float:
        if word in self.too_common:
            return 0.0
        if self.weighting == "tfidf":
            return self.idf.get(word, self.unseen_idf)
        if self.weighting == "sif":
            return self.sif_a / (self.sif_a + self.prob.get(word, 0.0))
        return 1.0

    def _pool(self, docs: list[list[str]]) -> np.ndarray:
        out = np.zeros((len(docs), self.vectors.dim), dtype=np.float32)
        for i, doc in enumerate(docs):
            total_w = 0.0
            for word in doc:
                vec = self.vectors.get(word)
                w = self._weight(word)
                if vec is None or w == 0:
                    continue
                out[i] += w * vec
                total_w += w
            if total_w > 0:
                out[i] /= total_w
        return out

    def transform(self, texts: list[str]) -> np.ndarray:
        docs = self.tokenize(texts)
        x = self._pool(docs)
        if self.pc is not None:
            x = x - np.outer(x @ self.pc, self.pc)
        self.last_coverage = self.coverage(docs)
        return normalize(x)

    def coverage(self, docs: list[list[str]]) -> dict:
        """Share of tokens (after stopwords) that have a PhoW2V vector, and posts left with no vector at all."""
        n_tokens = sum(len(d) for d in docs)
        n_found = sum(self.vectors.get(w) is not None for d in docs for w in d)
        empty = sum(not any(self.vectors.get(w) is not None for w in d) for d in docs)
        return {
            "token_coverage": round(n_found / max(n_tokens, 1), 4),
            "posts_without_vector": int(empty),
        }


def parse_args(config: dict) -> argparse.Namespace:
    cfg = config["features"]["phow2v"]
    p = argparse.ArgumentParser(description="PhoW2V pooled embeddings for each fold.")
    p.add_argument("--config", default="config/CONFIG.toml", help="Config file (default: config/CONFIG.toml)")
    p.add_argument("--folds", type=int, nargs="+", help="Folds to run, e.g. --folds 1 3 (default: all)")
    p.add_argument("--output-dir", help="Where to write .npy files (default: {paths.embeddings_dir}/phow2v)")
    add_test_arg(p)
    p.add_argument("--prepare-only", action="store_true", help="Only convert the PhoW2V download, then stop")

    h = p.add_argument_group("hyperparameters (defaults from [features.phow2v])")
    h.add_argument("--weighting", choices=WEIGHTINGS, default=cfg["weighting"], help="Token weights in the mean (default: %(default)s)")
    h.add_argument("--sif-a", type=float, default=cfg["sif_a"], help="SIF smoothing a, only with --weighting sif (default: %(default)s)")
    h.add_argument("--max-df", type=float, default=cfg["max_df"], help="Words in more than this share of train posts get weight 0 (default: %(default)s)")
    h.add_argument("--remove-pc", action=argparse.BooleanOptionalAction, default=cfg["remove_pc"], help="Subtract the first principal component (default: %(default)s)")
    return p.parse_args()


def main():
    config = load_config_from_argv()
    args = parse_args(config)
    cfg = config["features"]["phow2v"]
    vectors_dir = resolve(cfg["vectors_dir"])
    if not (vectors_dir / "vectors.npy").exists():
        PhoW2VVectors.prepare(resolve(cfg["archive"]), vectors_dir)
    if args.prepare_only:
        return

    vectors = PhoW2VVectors(vectors_dir)
    stop_words, stop_phrases = segmented_stopwords(config)
    params = {
        "weighting": args.weighting,
        "sif_a": args.sif_a,
        "max_df": args.max_df,
        "remove_pc": args.remove_pc,
    }
    out_dir = output_dir(config, BRANCH, args.output_dir)

    folds_info = {}
    pairs = [(n, v, load_texts(config, n)) for n, v in split_names(config, args.folds)]
    if args.test:
        pairs.append((TRAINVAL, "test", load_trainval(config)))
    for train_name, val_name, train in pairs:
        val = load_texts(config, val_name)
        emb = PhoW2VEmbedding(vectors, stop_words, stop_phrases, random_state=config["project"]["random_state"],
                              **params).fit(train)
        save_split(config, out_dir, train_name, emb.transform(train))
        train_cov = emb.last_coverage
        save_split(config, out_dir, val_name, emb.transform(val))
        val_cov = emb.last_coverage
        folds_info[train_name] = {
            "train_posts": len(train), "val_posts": len(val), "train": train_cov, "val": val_cov,
        }
        print(f"{train_name}: {len(train)} train / {len(val)} val posts, coverage train={train_cov} val={val_cov}")

    save_info(out_dir, {"branch": BRANCH, "vectors": str(cfg["archive"]), "dim": vectors.dim,
                        "params": params, "folds": folds_info})
    print(f"PhoW2V success! -> {out_dir}")


if __name__ == "__main__":
    main()
