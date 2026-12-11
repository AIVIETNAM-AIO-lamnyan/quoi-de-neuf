from pathlib import Path

import pandas as pd

# Paths relative to this file, so the script works from any working directory
SRC_DIR = Path(__file__).resolve().parent  # src/data/
DATA_DIR = SRC_DIR.parents[1] / "data"  # <repo>/data/
OUTPUT = SRC_DIR / "combined.csv"

csv_files = sorted(f for f in DATA_DIR.glob("*.csv") if f.name != "combined.csv")

combined = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

combined.to_csv(OUTPUT, index=False)

print(f"Concatenation success! {len(csv_files)} files, {len(combined)} rows -> {OUTPUT}")
