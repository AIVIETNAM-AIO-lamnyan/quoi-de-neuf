"""Plot the highest-test-S0 fold for each model and embedding pair."""

import argparse
from colorsys import hsv_to_rgb

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from src.analyze.plot_score import EMBEDDINGS, INK, MODELS, MUTED, load_scores
from src.config import load_config, resolve_path
from src.data.data_loader import load_test
from src.evaluation import extract_cluster_topics, rerank_cluster_topics
from src.models import load_frozen, load_frozen_dir
from src.pipeline.embeddings.bi_encoder import BiEncoderEmbedding
from src.pipeline.embeddings.common import segmented_stopwords


COLORS = ("#2169B1", "#DC5B22", "#008578", "#8852BB", "#C53970", "#AF8200", "#43942A", "#69412D")
GRID = "#DFE7ED"


def project(X, config):
    """Give identical vectors a single position. Keep all posts for prediction and topics."""
    vectors, indices, counts = np.unique(X, axis=0, return_index=True, return_counts=True)
    # The test set is small enough to compute all pairwise affinities directly.
    coords = TSNE(
        n_components=2,
        method="exact",
        learning_rate=10,
        perplexity=min(config["projection"]["tsne_perplexity"], len(vectors) - 1),
        random_state=config["project"]["random_state"],
        init="pca",
    ).fit_transform(vectors)
    return coords, indices, counts


def cluster_topics(texts, labels, words, config, post_vectors, encoder, term_cache):
    """Encode each distinct segmented term once across all folds and models."""
    params = config["topic_extraction"]
    display = config["visualization"]["topic_extraction"]
    candidates = extract_cluster_topics(
        texts, labels, words, ngram_range=tuple(params["ngram_range"]),
        min_df=params["min_df"], max_df=params["max_df"],
        min_corpus_df=params["min_corpus_df"], max_features=params["max_features"],
        top_k_words=display["candidate_words"],
    )
    terms = {term for topic in candidates.values() for term in topic["keywords"]}
    missing = sorted(terms.difference(term_cache))
    if missing:
        term_cache.update(zip(missing, encoder.transform(missing), strict=True))
    return rerank_cluster_topics(
        candidates, labels, post_vectors, term_cache,
        top_k_words=display["top_k_words"], semantic_weight=display["semantic_weight"],
        mmr_lambda=display["mmr_lambda"],
    )


def draw_2d(fig, coords, colors, sizes):
    ax = fig.add_axes([0.072, 0.15, 0.539, 0.65])
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=7)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel("t-SNE 1", color=MUTED, labelpad=7)
    ax.set_ylabel("t-SNE 2", color=MUTED, labelpad=7)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.08)
    ax.scatter(*coords.T, s=sizes, c=colors, edgecolors="white", linewidths=0.8, alpha=0.9)


def draw_legend(fig, topics, n_posts, palette):
    """Keep keywords outside the point cloud, including for small overlapping clusters."""
    left, right = 0.66, 0.96
    fig.text(left, 0.81, "TỪ KHÓA CỦA CỤM", color=MUTED, fontsize=10, weight="bold")
    fig.text(right, 0.81, "SỐ BÀI", ha="right", color=MUTED, fontsize=10, weight="bold")
    gap = min(0.146, 0.70 / len(topics))
    # Keep the spacing within each entry fixed in inches on taller figures.
    scale = 8 / fig.get_figheight()
    for rank, (label, topic) in enumerate(topics):
        y = 0.763 - rank * gap
        color = palette[label]
        count = topic["size"]
        fig.add_artist(Line2D([left + 0.005], [y], marker="o", markersize=10, color=color))
        fig.text(left + 0.019, y, f"Cụm {label}", va="center", color=INK, weight="bold", fontsize=12)
        fig.text(right, y, f"{count}  ({count / n_posts:.1%})".replace(".", ","),
                 va="center", ha="right", color=INK, fontsize=11)
        terms = " · ".join(topic["keywords"]).replace("_", " ")
        fig.text(left + 0.019, y - 0.032 * scale, terms or "Không có từ khóa đạt ngưỡng",
                 va="center", color=MUTED, fontsize=11)
        start = left + 0.019
        for end, tint in [(right, GRID), (start + (right - start) * count / n_posts, color)]:
            fig.add_artist(Line2D([start, end], [y - 0.059 * scale] * 2, color=tint, lw=2.6, solid_capstyle="round"))


def plot_clusters(name, embedding, fold, s0, projection, labels, topics):
    coords, indices, counts = projection
    ranked = sorted(topics.items(), key=lambda item: -item[1]["size"])
    palette = {
        label: COLORS[i] if i < len(COLORS) else hsv_to_rgb((i * 0.618) % 1, 0.82, 0.82)
        for i, (label, _) in enumerate(ranked)
    }
    colors = [palette[label] for label in labels[indices]]
    sizes = 58 * np.sqrt(counts)

    fig = Figure(figsize=(14, max(8, len(ranked))))
    title = f"{MODELS[name]}  ·  {EMBEDDINGS[embedding][0]}"
    fig.text(0.04, 0.916, title, color=INK, weight="bold", fontsize=22)
    fig.text(0.96, 0.919, f"Fold {fold}    /    t-SNE 2D",
             color=MUTED, ha="right", fontsize=14)
    fig.text(0.04, 0.862, f"Tập test   ·   {len(labels)} bài viết   ·   {len(ranked)} cụm",
             color=MUTED, fontsize=12)
    fig.text(0.96, 0.862, f"S₀ test cao nhất trong 3 fold   ·   {s0:.4f}".replace(".", ","),
             color=MUTED, ha="right", fontsize=12)
    for y in (0.837, 0.075):
        fig.add_artist(Line2D([0.04, 0.96], [y, y], color=GRID, lw=1))
    draw_2d(fig, coords, colors, sizes)
    draw_legend(fig, ranked, len(labels), palette)
    note = "Mỗi điểm là một bài viết."
    if len(coords) < len(labels):
        note = f"{len(coords)} vector khác nhau. Điểm càng lớn, càng nhiều bài trùng vector."
    fig.text(0.04, 0.031, note, color=MUTED, fontsize=10)
    fig.text(0.96, 0.031, "Từ khóa theo c-TF-IDF, Bi-encoder và MMR.", color=MUTED, fontsize=10, ha="right")
    return fig


def render(config):
    """Select folds for display only and share projections for matching test sets."""
    scores = load_scores(resolve_path(config["tuning"]["test_results_dir"]) / "by_fold.csv")["S0"]
    # load_scores orders folds by number, so idxmax breaks ties in favor of the first fold.
    best_folds = scores.idxmax(axis=1)
    groups = {}
    for (name, embedding), fold in best_folds.items():
        groups.setdefault((embedding, fold), []).append(name)

    output = resolve_path("results/figures/2d")
    output.mkdir(parents=True, exist_ok=True)
    words, _ = segmented_stopwords(config)
    cfg = config["features"]["bi_encoder"]
    encoder = BiEncoderEmbedding(resolve_path(cfg["model_dir"]), cfg["batch_size"], cfg["device"])
    term_cache = {}
    columns = ["url", config["data"]["segmented_column"]]
    for (embedding, fold), names in groups.items():
        test = load_test(config, embedding, fold)
        semantic = test if embedding == "bi_encoder" else load_test(config, "bi_encoder", fold)
        if not test.frame[columns].equals(semantic.frame[columns]):
            raise ValueError(f"{embedding}/fold{fold}: test posts do not match Bi-encoder rows")
        projection = project(test.X, config)
        for name in names:
            if name == "kmeans":
                path = resolve_path(config["paths"]["saved_model_dir"]) / f"fold{fold}" / "kmean"
                model, _ = load_frozen_dir(path)
            else:
                model, _ = load_frozen(config, embedding, name, fold)
            labels = model.predict(test.X)
            topics = cluster_topics(test.texts, labels, words, config, semantic.X, encoder, term_cache)
            s0 = scores.at[(name, embedding), fold]
            fig = plot_clusters(name, embedding, fold, s0, projection, labels, topics)
            dest = output / f"{name}_{embedding}_fold{fold}.png"
            fig.savefig(dest, dpi=160)
            print(dest, flush=True)

    # Only retire previously generated fold plots after all selected plots were saved.
    for (name, embedding), best_fold in best_folds.items():
        for fold in scores.columns:
            if fold != best_fold:
                (output / f"{name}_{embedding}_fold{fold}.png").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    with threadpool_limits(limits=1):
        render(load_config(parser.parse_args().config))
