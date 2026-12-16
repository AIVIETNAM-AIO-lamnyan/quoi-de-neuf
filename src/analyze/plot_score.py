"""Plot test scores S0–S5 for 21 frozen models. Run with python -m src.analyze.plot_score."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
METRICS = {
    "S0": ("S₀", "trên tập test theo mô hình và embedding"),
    "S1_sil": ("S₁", "· Silhouette cosine chuẩn hóa"),
    "S2_db": ("S₂", "· Davies–Bouldin chuẩn hóa"),
    "S3_ch": ("S₃", "· Calinski–Harabasz chuẩn hóa"),
    "S4_td": ("S₄", "· Độ đa dạng từ khóa"),
    "S5_tc": ("S₅", "· Độ nhất quán từ khóa (NPMI chuẩn hóa)"),
}
MODELS = {"kmeans": "KMeans", "gmm": "GMM", "agglomerative": "Agglomerative"}
EMBEDDINGS = {
    "tfidf_svd": ("TF-IDF + SVD", "#1666A8"),
    "phow2v": ("PhoW2V", "#B55209"),
    "bi_encoder": ("Bi-encoder", "#087B69"),
}
FOLDS = [1, 2, 3]
INK = "#172D43"
MUTED = "#4B6174"


def load_scores(path: Path) -> pd.DataFrame:
    """Return one row per tested pair, with columns grouped by score and fold."""
    data = pd.read_csv(path, usecols=["model", "embedding", "fold", *METRICS])
    # KMeans is only evaluated with the TF-IDF + SVD baseline.
    pairs = [("kmeans", "tfidf_svd"), *product(["gmm", "agglomerative"], EMBEDDINGS)]
    expected = pd.MultiIndex.from_tuples(pairs, names=["model", "embedding"])
    scores = data.pivot(index=["model", "embedding"], columns="fold", values=list(METRICS))
    scores = scores.reindex(index=expected, columns=pd.MultiIndex.from_product([METRICS, FOLDS]))
    values = scores.to_numpy()
    if len(data) != len(expected) * len(FOLDS) or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Expected scores S0–S5 in [0, 1] for each of 7 pairs × 3 folds.")
    return scores


def plot_scores(data: pd.DataFrame, metric: str = "S0") -> Figure:
    scores = data[metric]
    symbol, description = METRICS[metric]
    fig = Figure(figsize=(13, 6.8))
    ax = fig.add_axes([0.075, 0.17, 0.90, 0.65])
    fig.text(0.04, 0.92, f"Điểm {symbol} {description}",
             fontsize=20, weight="bold", color=INK)
    fig.text(0.04, 0.865, "7 tổ hợp × 3 fold, mỗi fold có tập test riêng. Điểm càng cao càng tốt.",
             fontsize=11, color=MUTED)

    models = scores.index.get_level_values("model")
    embeddings = scores.index.get_level_values("embedding")
    # Leave a wider gap between model groups than between embeddings.
    x = np.arange(len(scores)) + 0.65 * pd.factorize(models)[0]
    means = scores.mean(axis=1).to_numpy()
    lines = []
    for embedding, (_, color) in EMBEDDINGS.items():
        mask = embeddings == embedding
        lines.append((x[mask], means[mask]))
        ax.plot(x[mask], means[mask], color=color, linewidth=2, zorder=2)

    for pos, embedding, folds, mean in zip(x, embeddings, scores.to_numpy(), means):
        _, color = EMBEDDINGS[embedding]
        ax.boxplot(
            folds, positions=[pos], widths=0.46, whis=(0, 100), patch_artist=True,
            manage_ticks=False, zorder=3,
            boxprops=dict(facecolor=to_rgba(color, 0.15), edgecolor=color, linewidth=1.5),
            whiskerprops=dict(color=color, linewidth=1.5),
            capprops=dict(color=color, linewidth=1.5),
            medianprops=dict(color=INK, linewidth=2),
        )
        ax.scatter(pos, mean, marker="D", s=74, color=color, edgecolor="white", zorder=5)

    ax.set_xlim(x[0] - 0.6, x[-1] + 0.87)
    ax.margins(y=0.10)
    # Find room beside each diamond without covering a connecting line.
    points_per_unit = ax.get_window_extent().height * 72 / fig.dpi / np.ptp(ax.get_ylim())
    for pos, embedding, mean in zip(x, embeddings, means):
        crossings = [
            (np.interp(pos + 0.5, xs, ys) - mean) * points_per_unit
            for xs, ys in lines if xs[0] < pos + 0.5 < xs[-1]
        ]
        dy = next(d for d in (0, -14, 14, -26, 26, -38, 38)
                  if all(abs(d - line) >= 11 for line in crossings))
        ax.annotate(f"{mean:.4f}".replace(".", ","), (pos + 0.28, mean),
                    xytext=(0, dy), textcoords="offset points", va="center",
                    color=EMBEDDINGS[embedding][1], fontsize=10, weight="bold", zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.4))

    ax.set_xticks(x, [EMBEDDINGS[e][0] for e in embeddings], fontsize=10)
    for tick, embedding in zip(ax.get_xticklabels(), embeddings):
        tick.set_color(EMBEDDINGS[embedding][1])
    for model, name in MODELS.items():
        group = x[models == model]
        ax.text(group.mean(), -0.125, name, transform=ax.get_xaxis_transform(),
                ha="center", color=INK, fontsize=12, weight="bold")
    for i in np.flatnonzero(models[:-1] != models[1:]):
        ax.axvline((x[i] + x[i + 1]) / 2, ymin=-0.14, color="#CFDBE4", clip_on=False, zorder=0)

    ax.set_ylabel(f"Điểm {symbol}", fontsize=11, color=INK, labelpad=10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.tick_params(length=0, pad=10)
    ax.tick_params(axis="y", colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E8EF")
    fig.legend(handles=[
        Line2D([], [], color=INK, linewidth=2, label="Trung vị"),
        Line2D([], [], color=INK, marker="D", linewidth=2, label="Trung bình 3 fold"),
    ], loc="center right", bbox_to_anchor=(0.98, 0.873), frameon=False,
       ncols=2, labelcolor=INK, columnspacing=1.2, handletextpad=0.45)
    return fig


def main() -> None:
    scores = load_scores(ROOT / "results/test/by_fold.csv")
    output_dir = ROOT / "results/figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric in METRICS:
        suffix = "" if metric == "S0" else f"_{metric[:2].lower()}"
        output = output_dir / f"plot_score{suffix}.png"
        plot_scores(scores, metric).savefig(output, dpi=200)
        print(output)


if __name__ == "__main__":
    main()
