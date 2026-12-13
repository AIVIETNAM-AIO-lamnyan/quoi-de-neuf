import argparse
import tomllib
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve(path):
    """Relative paths in the config or on the command line are relative to the repo root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


parser = argparse.ArgumentParser(description="Merge the daily crawl CSVs into one file.")
parser.add_argument("--config", default="config/CONFIG.toml", help="Config file (default: config/CONFIG.toml)")
parser.add_argument("--input-dir", help="Folder with the daily CSVs (default: paths.raw_data_dir)")
parser.add_argument("--pattern", help="Glob for the daily CSVs (default: paths.raw_data_pattern)")
parser.add_argument("--output", help="Merged CSV to write (default: paths.combined_csv)")
args = parser.parse_args()

with open(resolve(args.config), "rb") as f:
    paths = tomllib.load(f)["paths"]

input_dir = resolve(args.input_dir or paths["raw_data_dir"])
pattern = args.pattern or paths["raw_data_pattern"]
output = resolve(args.output or paths["combined_csv"])

# The pattern only matches daily files, so combined/preprocessed outputs in the same folder are skipped
csv_files = sorted(f for f in input_dir.glob(pattern) if f.resolve() != output.resolve())
if not csv_files:
    raise SystemExit(f"No files matching {pattern} in {input_dir}")

combined = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

output.parent.mkdir(parents=True, exist_ok=True)
combined.to_csv(output, index=False)

print(f"Concatenation success! {len(csv_files)} files, {len(combined)} rows -> {output}")
