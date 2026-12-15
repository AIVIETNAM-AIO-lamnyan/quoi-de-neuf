"""Word segmentation of the cleaned posts with pyvi.

Input:  data.text_column of paths.input_csv (written by preprocess.py).
Output: the same CSV with data.segmented_column added. Syllables of one word are joined by "_"
        ("bóng đá" -> "bóng_đá"), punctuation is separated by spaces ("hay," -> "hay ,"), and case is kept.

Pipeline order: preprocess.py -> segment.py -> split.py, so every split CSV contains the column.

    uv run --project config python -m src.data.segment [--input CSV] [--output CSV]
"""

import argparse
import warnings

import pandas as pd

from src.config import load_config, resolve_path


def segment(texts) -> list[str]:
    """Word-segment each text."""
    # pyvi's source has invalid escape sequences; Python warns the first time it compiles it
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        from pyvi import ViTokenizer

    return [ViTokenizer.tokenize(str(t)) for t in texts]


def main():
    parser = argparse.ArgumentParser(description="Word-segment the cleaned posts with pyvi.")
    parser.add_argument("--config", default="config/CONFIG.toml", help="Config file (default: config/CONFIG.toml)")
    parser.add_argument("--input", help="Cleaned CSV from preprocess.py (default: paths.input_csv)")
    parser.add_argument("--output", help="CSV to write (default: same as --input, the column is added in place)")
    args = parser.parse_args()

    config = load_config(args.config)

    input_path = resolve_path(args.input or config["paths"]["input_csv"])
    output_path = resolve_path(args.output) if args.output else input_path
    text_col = config["data"]["text_column"]
    seg_col = config["data"]["segmented_column"]

    df = pd.read_csv(input_path)
    df[seg_col] = segment(df[text_col].fillna(""))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    n_compounds = df[seg_col].str.count(r"\S+_\S+").sum()
    print(f"Segmentation success! {len(df)} posts, {n_compounds} multi-syllable words -> {output_path} [{seg_col}]")


if __name__ == "__main__":
    main()
