"""Split three consecutive folds by whole days or by sampling within each day."""

import argparse
from itertools import combinations, product

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path


MAX_DAY_GAP = 5
MAX_POST_GAP = 100
PARTS = ("train", "val", "test")


def load_posts(config, input_path=None):
    split = config["split"]
    df = pd.read_csv(resolve_path(input_path or config["paths"]["input_csv"]))
    timestamps = pd.to_datetime(df[split["date_column"]], utc=True, format="ISO8601")
    return df, timestamps.dt.tz_convert(split["timezone"])


def daily_counts(df, day, config) -> pd.Series:
    vi_days = day[df[config["data"]["language_column"]] == "vi"]
    if vi_days.empty or vi_days.isna().any():
        raise ValueError("Expected Vietnamese posts with valid publication dates.")
    return vi_days.dt.normalize().value_counts().sort_index()


def find_folds(daily: pd.Series) -> list[pd.Series]:
    """Maximize retained posts in three consecutive, nonempty calendar windows.

    Break ties by smaller post spread, then smaller duration spread.
    Daily counts include zero days so every index step is one calendar day.
    """
    daily = daily.sort_index().asfreq("D", fill_value=0)
    prefix = np.r_[0, daily.to_numpy().cumsum()]
    best = None
    # Each triple is its shortest duration plus three offsets, at least one zero.
    offsets = [d for d in product(range(MAX_DAY_GAP + 1), repeat=3) if min(d) == 0]
    for shortest in range(1, len(daily) // 3 + 1):
        for x, y, z in offsets:
            a = shortest + x
            b = a + shortest + y
            end = b + shortest + z
            if end > len(daily):
                continue
            # Evaluate all start days together using cumulative counts at the four cuts.
            starts = np.arange(len(daily) - end + 1)
            totals = np.diff(prefix[starts[:, None] + [0, a, b, end]], axis=1)
            spread = np.ptp(totals, axis=1)
            valid = (totals.min(axis=1) > 0) & (spread <= MAX_POST_GAP)
            for i in starts[valid]:
                score = (int(totals[i].sum()), -int(spread[i]), -max(x, y, z))
                if best is None or score > best:
                    best = score
                    cuts = [i, i + a, i + b, i + end]
    if best is None:
        raise ValueError("No three nonempty consecutive windows satisfy the day and post limits.")
    return [daily.iloc[left:right] for left, right in zip(cuts, cuts[1:])]


def _check_ratios(ratios) -> np.ndarray:
    targets = np.asarray(ratios, dtype=float)
    if targets.shape != (3,) or not (targets > 0).all() or not np.isclose(targets.sum(), 1):
        raise ValueError("Expected positive train, val and test fractions summing to one.")
    return targets


def vertical_split(fold: pd.Series, ratios=(0.70, 0.15, 0.15)) -> dict[str, pd.Series]:
    """Minimize squared post-share errors over two chronological day boundaries.

    Each part must have posts. Ties use the earliest cuts, so intervening empty
    dates belong to the following part.
    """
    targets = _check_ratios(ratios)
    prefix = np.r_[0, fold.to_numpy().cumsum()]
    total = prefix[-1]
    best = None
    for i, j in combinations(range(1, len(fold)), 2):
        sizes = np.array([prefix[i], prefix[j] - prefix[i], total - prefix[j]])
        if sizes.min() <= 0:
            continue
        error = np.sum((sizes / total - targets) ** 2)
        if best is None or error < best[0]:
            best = (error, i, j)
    if best is None:
        raise ValueError("Each fold needs at least three distinct days with posts.")
    _, i, j = best
    return {"train": fold.iloc[:i], "val": fold.iloc[i:j], "test": fold.iloc[j:]}


def horizontal_split(fold: pd.Series, ratios=(0.70, 0.15, 0.15)) -> dict[str, pd.Series]:
    """Allocate daily post counts, carrying rounding differences within this fold."""
    targets = _check_ratios(ratios)
    counts = np.zeros((len(fold), 3), dtype=int)
    deficit = np.zeros(3)
    for row, n in zip(counts, fold):
        if n == 0:
            continue
        deficit += n * targets
        if n >= 3:
            row[:] = 1
        else:
            row[0] = 1
            if n == 2:
                row[1 + deficit[1:].argmax()] = 1
        deficit -= row
        for _ in range(n - row.sum()):
            k = deficit.argmax()
            row[k] += 1
            deficit[k] -= 1
    if (counts.sum(axis=0) == 0).any():
        raise ValueError("Too few posts to fill all three parts under the daily allocation rules.")
    return {name: pd.Series(counts[:, i], index=fold.index) for i, name in enumerate(PARTS)}


def write_splits(df, timestamps, splits, output_dir, seed=42):
    """Shuffle assignments within shared days, then save rows in publication order."""
    rng = np.random.default_rng(seed)
    ordered = timestamps.sort_values(kind="stable")
    days = ordered.dt.normalize()
    groups = days.groupby(days).indices
    for number, parts in enumerate(splits, 1):
        folder = output_dir / f"fold{number}"
        folder.mkdir(parents=True, exist_ok=True)
        allocation = pd.DataFrame(parts).fillna(0).astype(int)
        assignment = np.full(len(days), -1)
        for day, counts in allocation.iterrows():
            if not counts.sum():
                continue
            positions = groups[day]
            labels = np.repeat(np.arange(3), counts.to_numpy())
            if (counts > 0).sum() > 1:
                rng.shuffle(labels)
            assignment[positions] = labels
        for i, name in enumerate(PARTS):
            df.loc[ordered.index[assignment == i]].to_csv(folder / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/CONFIG.toml")
    parser.add_argument("--input", help="Preprocessed CSV (default: paths.input_csv)")
    parser.add_argument("--output-dir", help="Override the CSV output directory")
    strategies = {"vertical": vertical_split, "horizontal": horizontal_split}
    parser.add_argument("--strategy", choices=strategies, default="vertical",
                        help="Split by whole days (vertical, default) or within each day (horizontal)")
    parser.add_argument("--analyze-folds", action="store_true", help="Preview the split without writing CSVs")
    args = parser.parse_args()
    config = load_config(args.config)
    split_cfg = config["split"]
    df, timestamps = load_posts(config, args.input)
    daily = daily_counts(df, timestamps, config)
    folds = find_folds(daily)
    strategy = args.strategy
    splits = [strategies[strategy](fold, split_cfg["ratios"]) for fold in folds]
    seed = config["project"]["random_state"]
    print(f"Strategy: {strategy}" + (f" (seed {seed})" if strategy == "horizontal" else ""))
    for number, (fold, parts) in enumerate(zip(folds, splits), 1):
        print(f"Fold {number}: {fold.index[0]:%Y-%m-%d} to {fold.index[-1]:%Y-%m-%d}, {fold.sum()} posts")
        for name, part in parts.items():
            period = (f"{part.index[0]:%Y-%m-%d} to {part.index[-1]:%Y-%m-%d}" if strategy == "vertical"
                      else f"{(part > 0).sum()} active days")
            print(f"  {name:5} {period}  {part.sum():4} posts ({part.sum() / fold.sum():.2%})")
    print(f"Outside the three folds: {daily.sum() - sum(f.sum() for f in folds)} posts")
    if not args.analyze_folds:
        vi = df[config["data"]["language_column"]] == "vi"
        output_dir = resolve_path(args.output_dir or split_cfg["output_dir"])
        write_splits(df.loc[vi], timestamps.loc[vi], splits, output_dir, seed)


if __name__ == "__main__":
    main()
