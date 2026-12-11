from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "CONFIG.toml"

# Clean, accessible color palette supporting up to 15+ clusters
PALETTE = [
    "#2563EB",
    "#DC2626",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
    "#DB2777",
    "#65A30D",
    "#4F46E5",
    "#EA580C",
    "#0D9488",
    "#9333EA",
    "#CA8A04",
    "#0284C7",
    "#E11D48",
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.55,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def short_label(topic: dict, max_words: int = 3) -> str:
    kws = topic.get("keywords", [])[:max_words]
    return f"C{topic['cluster_id']}: {', '.join(kws)}"


def plot_clustering_metrics(metrics_df: pd.DataFrame, best_k: int, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ks = metrics_df["k"]

    specs = [
        ("inertia", "Inertia / WCSS (Elbow Method)", "Inertia (↓)", "#1D4ED8"),
        ("silhouette_cosine", "Silhouette Score (metric='cosine')", "Silhouette (↑)", "#059669"),
        ("davies_bouldin", "Davies-Bouldin Index (DBI)", "DBI (↓)", "#DC2626"),
        ("calinski_harabasz", "Calinski-Harabasz Index (CH)", "CH Score (↑)", "#7C3AED"),
    ]

    for ax, (col, title, ylabel, color) in zip(axes.flat, specs):
        ax.plot(ks, metrics_df[col], marker="o", linewidth=2.2, markersize=6, color=color)
        ax.axvline(best_k, color="#0F172A", linestyle=":", linewidth=1.6, label=f"Best k={best_k}")
        best_val = metrics_df.loc[metrics_df["k"] == best_k, col].iloc[0]
        ax.scatter([best_k], [best_val], s=95, color="#F59E0B", edgecolor="#0F172A", zorder=5)
        ax.set_title(title)
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(ks)
        ax.legend(loc="best", frameon=True)

    fig.suptitle(
        "Baseline K-Means++ — Clustering Evaluation Metrics Across k",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_topic_quality(metrics_df: pd.DataFrame, best_k: int, target_td: float, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ks = metrics_df["k"]

    # Topic Diversity
    ax = axes[0]
    ax.plot(ks, metrics_df["topic_diversity"], marker="o", linewidth=2.2, color="#0891B2")
    ax.axhline(target_td, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Target TD ≥ {target_td}")
    ax.axvline(best_k, color="#0F172A", linestyle=":", linewidth=1.5, label=f"Best k={best_k}")
    ax.set_ylim(0, 1.08)
    ax.set_title("Topic Diversity (TD)")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("TD (↑)")
    ax.set_xticks(ks)
    ax.legend(loc="lower left", frameon=True)

    # Topic Coherence NPMI
    ax = axes[1]
    ax.plot(ks, metrics_df["topic_coherence_npmi"], marker="o", linewidth=2.2, color="#D97706")
    ax.axhline(0.0, color="#64748B", linestyle="-", linewidth=1.0, alpha=0.6)
    ax.axvline(best_k, color="#0F172A", linestyle=":", linewidth=1.5, label=f"Best k={best_k}")
    ax.set_title("Topic Coherence (NPMI)")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("NPMI (↑)")
    ax.set_xticks(ks)
    ax.legend(loc="best", frameon=True)

    # Composite Score
    ax = axes[2]
    colors = ["#F59E0B" if k == best_k else "#2563EB" for k in ks]
    ax.bar(ks, metrics_df["composite_score"], color=colors, edgecolor="#1E293B", linewidth=0.6)
    ax.set_title("Composite Selection Score")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Composite Score (↑)")
    ax.set_xticks(ks)
    best_score = metrics_df.loc[metrics_df["k"] == best_k, "composite_score"].iloc[0]
    ax.annotate(
        f"k={best_k}\n({best_score:.3f})",
        xy=(best_k, best_score),
        xytext=(best_k, best_score + 0.04),
        ha="center",
        fontsize=9,
        fontweight="bold",
    )
    ax.set_ylim(0, max(metrics_df["composite_score"].max() + 0.14, 0.85))

    fig.suptitle(
        "Baseline Topic Quality & Optimal k Selection",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cluster_sizes_and_coherence(topics: list[dict], best_k: int, out_path: Path) -> None:
    topics_sorted = sorted(topics, key=lambda t: t["size"], reverse=True)
    labels = [short_label(t, max_words=3) for t in topics_sorted]
    sizes = [t["size"] for t in topics_sorted]
    pcts = [t["size_pct"] for t in topics_sorted]
    npmis = [t["coherence_npmi"] for t in topics_sorted]
    colors = [PALETTE[t["cluster_id"] % len(PALETTE)] for t in topics_sorted]

    y = np.arange(len(topics_sorted))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, max(5.5, len(topics) * 0.55)), sharey=True)

    # Size bars
    bars1 = ax1.barh(y, sizes, color=colors, edgecolor="#1E293B", linewidth=0.5, alpha=0.9)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Number of Posts")
    ax1.set_title("Cluster Size Distribution")
    for bar, sz, pct in zip(bars1, sizes, pcts):
        ax1.text(sz + max(sizes) * 0.015, bar.get_y() + bar.get_height() / 2, f"{sz} ({pct:.1f}%)", va="center", fontsize=8.5)
    ax1.set_xlim(0, max(sizes) * 1.24)

    # NPMI bars
    bars2 = ax2.barh(y, npmis, color=colors, edgecolor="#1E293B", linewidth=0.5, alpha=0.9)
    ax2.axvline(0.0, color="#0F172A", linewidth=1.0)
    ax2.set_xlabel("NPMI Coherence (↑)")
    ax2.set_title("Per-Cluster Topic Coherence (NPMI)")
    span = max(max(npmis) - min(0.0, min(npmis)), 0.1)
    for bar, val in zip(bars2, npmis):
        offset = span * 0.025 if val >= 0 else -span * 0.025
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha=ha, fontsize=8.5)
    ax2.set_xlim(min(0.0, min(npmis)) - span * 0.12, max(npmis) + span * 0.18)

    fig.suptitle(
        f"Baseline Best Model (k={best_k}) — Cluster Sizes & Per-Cluster NPMI",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_2d_projections(posts_df: pd.DataFrame, topics: list[dict], summary: dict, out_path: Path) -> None:
    pca_var = summary.get("features", {}).get("pca_2d_explained_variance_ratio", [0.0, 0.0])
    topic_map = {t["cluster_id"]: t for t in topics}
    cluster_ids = sorted(topic_map)

    fig, (ax_pca, ax_tsne) = plt.subplots(1, 2, figsize=(16, 7))
    panels = [
        (
            ax_pca,
            "pca_x",
            "pca_y",
            f"PCA 2D ({pca_var[0]*100:.1f}% + {pca_var[1]*100:.1f}% var)",
            f"PCA 1 ({pca_var[0]*100:.1f}%)",
            f"PCA 2 ({pca_var[1]*100:.1f}%)",
        ),
        (
            ax_tsne,
            "tsne_x",
            "tsne_y",
            "t-SNE 2D Projection",
            "t-SNE 1",
            "t-SNE 2",
        ),
    ]

    handles = []
    labels = []
    for panel_idx, (ax, x_col, y_col, title, xlabel, ylabel) in enumerate(panels):
        if x_col not in posts_df.columns or y_col not in posts_df.columns:
            ax.set_visible(False)
            continue

        for cid in cluster_ids:
            sub = posts_df[posts_df["cluster_id"] == cid]
            color = PALETTE[cid % len(PALETTE)]
            sc = ax.scatter(
                sub[x_col],
                sub[y_col],
                s=22,
                alpha=0.65,
                color=color,
                edgecolors="white",
                linewidths=0.25,
            )
            if panel_idx == 0:
                handles.append(sc)
                labels.append(f"{short_label(topic_map[cid], 3)} (n={len(sub)})")

            cx, cy = sub[x_col].mean(), sub[y_col].mean()
            ax.text(
                cx,
                cy,
                f"C{cid}",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#FFFFFF",
                bbox=dict(boxstyle="circle,pad=0.25", facecolor=color, edgecolor="#0F172A", linewidth=0.8),
            )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(3, max(1, (len(labels) + 2) // 3)),
        bbox_to_anchor=(0.5, -0.10),
        frameon=True,
        fontsize=9,
    )
    fig.suptitle(
        f"Baseline Best Model (k={len(cluster_ids)}) — 2D Cluster Projections (N={len(posts_df):,})",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_top_keywords_grid(topics: list[dict], best_k: int, out_path: Path) -> None:
    topics_sorted = sorted(topics, key=lambda t: t["cluster_id"])
    n_cols = 5 if len(topics_sorted) >= 5 else len(topics_sorted)
    n_rows = int(np.ceil(len(topics_sorted) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 3.8))
    axes_flat = np.atleast_1d(axes).flat

    for ax, topic in zip(axes_flat, topics_sorted):
        scored = topic.get("keywords_scored", [])[:10]
        terms = [item["term"] for item in scored][::-1]
        scores = [item["score"] for item in scored][::-1]
        color = PALETTE[topic["cluster_id"] % len(PALETTE)]

        ax.barh(terms, scores, color=color, alpha=0.88, edgecolor="#1E293B", linewidth=0.4)
        ax.set_title(f"C{topic['cluster_id']} (n={topic['size']}, NPMI={topic['coherence_npmi']:.2f})", fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8.5)
        ax.set_xlabel("c-TF-IDF", fontsize=8)

    for ax in list(axes_flat)[len(topics_sorted) :]:
        ax.set_visible(False)

    fig.suptitle(
        f"Baseline Best Model (k={best_k}) — Top-10 c-TF-IDF Keywords per Cluster",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_weekly_trends(weekly_df: pd.DataFrame, topics: list[dict], out_path: Path, min_week_posts: int = 10) -> None:
    if weekly_df.empty:
        return

    filtered = weekly_df[weekly_df["week_total"] >= min_week_posts].copy()
    if filtered.empty:
        filtered = weekly_df.copy()

    topic_map = {t["cluster_id"]: t for t in topics}
    pivot_share = (
        filtered.pivot_table(index="week_start", columns="cluster_id", values="week_share", aggfunc="sum", fill_value=0.0)
        .sort_index()
    )
    week_counts = filtered.groupby("week_start")["week_total"].first().reindex(pivot_share.index)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.8), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]}
    )

    cids = list(pivot_share.columns)
    colors = [PALETTE[c % len(PALETTE)] for c in cids]
    labels = [short_label(topic_map[c], 2) for c in cids]

    x = np.arange(len(pivot_share.index))
    ax1.stackplot(x, [pivot_share[c].to_numpy() for c in cids], labels=labels, colors=colors, alpha=0.85)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Topic Share")
    ax1.set_title(f"Weekly Topic Share Over Time (weeks with ≥ {min_week_posts} posts)")
    ax1.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5, frameon=True)

    ax2.bar(x, week_counts.to_numpy(), color="#334155", alpha=0.85, edgecolor="#0F172A", linewidth=0.5)
    for xi, cnt in zip(x, week_counts.to_numpy()):
        ax2.text(xi, cnt + max(week_counts) * 0.03, str(int(cnt)), ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylabel("Posts / Week")
    ax2.set_xlabel("Week Start (UTC)")
    ax2.set_title("Total Preprocessed Posts per Week")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pivot_share.index, rotation=25, ha="right")
    ax2.set_ylim(0, max(week_counts) * 1.18)

    fig.suptitle(
        "Baseline Preliminary Temporal Distribution (DTM View)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_plots(config_path: Path, results_dir_override: str | None = None, out_dir_override: str | None = None) -> list[Path]:
    setup_style()
    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    results_dir = resolve_path(results_dir_override or config["paths"]["results_dir"])
    out_dir = resolve_path(out_dir_override) if out_dir_override else (results_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = load_json(results_dir / "baseline_summary.json")
    metrics_df = pd.DataFrame(load_json(results_dir / "baseline_metrics_by_k.json"))
    topics = load_json(results_dir / "baseline_topics_best.json")
    posts_df = pd.DataFrame(load_json(results_dir / "baseline_clustered_posts.json"))
    weekly_df = pd.DataFrame(load_json(results_dir / "baseline_weekly_trends.json"))

    best_k = int(summary["best_model"]["k"])
    target_td = float(config["evaluation"].get("target_min_topic_diversity", 0.5))

    saved: list[Path] = []
    targets = [
        (out_dir / "01_elbow_and_clustering_metrics.png", lambda p: plot_clustering_metrics(metrics_df, best_k, p)),
        (out_dir / "02_topic_quality_and_selection.png", lambda p: plot_topic_quality(metrics_df, best_k, target_td, p)),
        (out_dir / "03_cluster_sizes_and_coherence.png", lambda p: plot_cluster_sizes_and_coherence(topics, best_k, p)),
        (out_dir / "04_clusters_2d_pca_tsne.png", lambda p: plot_2d_projections(posts_df, topics, summary, p)),
        (out_dir / "05_top_keywords_ctfidf.png", lambda p: plot_top_keywords_grid(topics, best_k, p)),
        (out_dir / "06_weekly_topic_trends.png", lambda p: plot_weekly_trends(weekly_df, topics, p)),
    ]

    for path, fn in targets:
        fn(path)
        saved.append(path)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate analysis plots from baseline JSON results.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to config/CONFIG.toml.")
    parser.add_argument("--results-dir", type=str, default=None, help="Optional override for baseline results dir.")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional override for output figures dir.")
    args = parser.parse_args()

    saved = generate_all_plots(resolve_path(args.config), args.results_dir, args.out_dir)
    print(f"Generated {len(saved)} figures:")
    for p in saved:
        print(f"  - {p.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
