"""Split the preprocessed posts by date into folds and a test set.

Writes one folder per fold: {split.output_dir}/fold{i}/train.csv, val.csv and test.csv.
The test posts are the same for every fold; each fold folder holds a copy.
Dates come from [split] in config/CONFIG.toml (whole local days, both ends inclusive).
"""
import argparse
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve(path):
    """Relative paths in the config or on the command line are relative to the repo root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


parser = argparse.ArgumentParser(description="Split the preprocessed posts by date into folds and a test set.")
parser.add_argument("--config", default="config/CONFIG.toml", help="Config file (default: config/CONFIG.toml)")
parser.add_argument("--input", help="Preprocessed CSV (default: paths.input_csv)")
parser.add_argument("--output-dir", help="Folder for the fold folders (default: split.output_dir)")
args = parser.parse_args()

with open(resolve(args.config), "rb") as f:
    config = tomllib.load(f)
split_cfg = config["split"]

input_path = resolve(args.input or config["paths"]["input_csv"])
output_dir = resolve(args.output_dir or split_cfg["output_dir"])

# Every date block as (name, first day, last day), dates inclusive
blocks = []
for i, fold in enumerate(split_cfg["folds"], start=1):
    blocks.append((f"fold{i}/train", *fold["train"]))
    blocks.append((f"fold{i}/val", *fold["val"]))
blocks.append(("test", *split_cfg["test"]))
blocks = [(name, date.fromisoformat(start), date.fromisoformat(end)) for name, start, end in blocks]

# Blocks must not overlap, or the same post would land in two sets
for name, start, end in blocks:
    if start > end:
        raise SystemExit(f"{name}: start {start} is after end {end}")
ordered = sorted(blocks, key=lambda b: b[1])
for (name_a, _, end_a), (name_b, start_b, _) in zip(ordered, ordered[1:]):
    if start_b <= end_a:
        raise SystemExit(f"{name_a} and {name_b} overlap ({start_b} <= {end_a})")

df = pd.read_csv(input_path)

# Local calendar day of each post
day = (
    pd.to_datetime(df[split_cfg["date_column"]], utc=True, format="ISO8601")
    .dt.tz_convert(split_cfg["timezone"])
    .dt.date
)

fold_dirs = [output_dir / f"fold{i}" for i in range(1, len(split_cfg["folds"]) + 1)]
used = pd.Series(False, index=df.index)
for name, start, end in blocks:
    mask = (day >= start) & (day <= end)
    used |= mask
    # The test set goes into every fold folder
    targets = [d / "test.csv" for d in fold_dirs] if name == "test" else [output_dir / f"{name}.csv"]
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        df[mask].to_csv(path, index=False)
    print(f"{name:12s} {start} - {end}: {mask.sum():4d} posts")

print(f"Split success! {used.sum()} of {len(df)} posts used, {(~used).sum()} skipped -> {output_dir}")
