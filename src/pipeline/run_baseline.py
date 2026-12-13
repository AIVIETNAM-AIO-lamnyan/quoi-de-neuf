from __future__ import annotations

import argparse
import json
import time
import tomllib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.manifold import TSNE

from src.pipeline.evaluation import (
    compute_topic_coherence_npmi,
    compute_topic_diversity,
    evaluate_clustering,
    extract_cluster_topics,
    score_and_select_best,
)
from src.pipeline.text_features import (
    build_tfidf_svd_features,
    load_stopwords,
    strip_stop_phrases,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "CONFIG.toml"


def resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def compute_centroid_distances(
    features: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Euclidean distance and cosine similarity from each point to its centroid."""
    assigned_centroids = centroids[labels]
    euclidean_dist = np.linalg.norm(features - assigned_centroids, axis=1)

    feat_norms = np.linalg.norm(features, axis=1, keepdims=True)
    feat_norms[feat_norms == 0] = 1.0
    cent_norms = np.linalg.norm(assigned_centroids, axis=1, keepdims=True)
    cent_norms[cent_norms == 0] = 1.0
    cosine_sim = np.sum((features / feat_norms) * (assigned_centroids / cent_norms), axis=1)
    return euclidean_dist, cosine_sim


def build_weekly_trends(df_clustered: pd.DataFrame) -> pd.DataFrame:
    """Aggregate post counts and weekly shares by ISO week and cluster_id."""
    if "posted_at" not in df_clustered.columns:
        return pd.DataFrame(
            columns=["week_start", "cluster_id", "topic_label", "post_count", "week_total", "week_share"]
        )

    temp = df_clustered.copy()
    ts = pd.to_datetime(temp["posted_at"], utc=True, errors="coerce")
    temp = temp[ts.notna()].copy()
    if temp.empty:
        return pd.DataFrame(
            columns=["week_start", "cluster_id", "topic_label", "post_count", "week_total", "week_share"]
        )

    temp["week_start"] = ts[ts.notna()].dt.tz_convert(None).dt.to_period("W").apply(lambda p: p.start_time.date().isoformat())
    grouped = (
        temp.groupby(["week_start", "cluster_id", "topic_label"], as_index=False)
        .size()
        .rename(columns={"size": "post_count"})
    )
    week_totals = grouped.groupby("week_start")["post_count"].transform("sum")
    grouped["week_total"] = week_totals
    grouped["week_share"] = (grouped["post_count"] / grouped["week_total"]).round(4)
    return grouped.sort_values(["week_start", "cluster_id"]).reset_index(drop=True)


def build_validation_sample(
    df_clustered: pd.DataFrame,
    ratio: float = 0.1,
    min_per_cluster: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """Draw a stratified sample (default 10%) per cluster for manual/LLM validation."""
    rng = np.random.default_rng(random_state)
    sampled_frames: list[pd.DataFrame] = []

    for cid, group in df_clustered.groupby("cluster_id"):
        target_n = max(min_per_cluster, int(np.ceil(len(group) * ratio)))
        target_n = min(target_n, len(group))
        chosen_idx = rng.choice(group.index.to_numpy(), size=target_n, replace=False)
        sampled_frames.append(group.loc[chosen_idx])

    sample_df = pd.concat(sampled_frames, ignore_index=False).sort_values(
        ["cluster_id", "cosine_sim_to_centroid"], ascending=[True, False]
    )
    cols = [
        c
        for c in [
            "cluster_id",
            "topic_label",
            "url",
            "posted_at",
            "text",
            "clean_text",
            "cosine_sim_to_centroid",
        ]
        if c in sample_df.columns
    ]
    out = sample_df[cols].copy()
    out["human_match"] = ""
    out["notes"] = ""
    return out.reset_index(drop=True)


def run_baseline(
    config: dict[str, Any],
    input_override: str | None = None,
    fixed_k_override: int | None = None,
    results_dir_override: str | None = None,
) -> dict[str, Any]:
    """Execute the full baseline pipeline and write JSON/CSV outputs."""
    t_start = time.time()
    proj_meta = config["project"]
    paths_cfg = config["paths"]
    random_state = int(proj_meta.get("random_state", 42))

    data_cfg = config["data"]
    feat_cfg = config["features"]
    tfidf_cfg = feat_cfg["tfidf"]
    svd_cfg = feat_cfg["svd"]
    clust_cfg = config["hyperparams"]["kmeans"]
    topic_cfg = config["topic_extraction"]
    eval_cfg = config["evaluation"]
    proj_cfg = config["projection"]

    input_path = resolve_path(input_override or paths_cfg["input_csv"])
    stopwords_path = resolve_path(paths_cfg["stopwords_file"])
    results_dir = resolve_path(results_dir_override or paths_cfg["results_dir"])
    saved_model_dir = resolve_path(paths_cfg["saved_model_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    saved_model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset (already cleaned and filtered by src/data/preprocess.py)
    df = pd.read_csv(input_path)
    text_col = data_cfg["text_column"]
    if text_col not in df.columns:
        raise ValueError(
            f"Column '{text_col}' not found in {input_path}. Run script/pipeline.sh to generate it."
        )

    # 2. Load stopwords & strip multi-word stop-phrases
    unigram_sw, phrase_sw = load_stopwords(stopwords_path)
    if feat_cfg.get("english_stopwords", False):
        # Posts can be English too (see preprocessing.languages)
        english_sw = set(ENGLISH_STOP_WORDS) | set(feat_cfg.get("english_stopwords_extra", []))
        english_sw -= set(feat_cfg.get("english_stopwords_exclude", []))
        unigram_sw = sorted(set(unigram_sw) | english_sw)
    texts_cleaned = strip_stop_phrases(df[text_col].tolist(), phrase_sw)

    # 3. Vectorize (TF-IDF) + Reduce Dimensionality (TruncatedSVD) + L2 Normalize
    feat_bundle = build_tfidf_svd_features(
        texts=texts_cleaned,
        stop_words=unigram_sw,
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        min_df=int(tfidf_cfg["min_df"]),
        max_df=float(tfidf_cfg["max_df"]),
        max_features=int(tfidf_cfg["max_features"]),
        sublinear_tf=bool(tfidf_cfg["sublinear_tf"]),
        lowercase=bool(tfidf_cfg["lowercase"]),
        svd_components=int(svd_cfg["n_components"]),
        svd_n_iter=int(svd_cfg.get("n_iter", 10)),
        l2_normalize=bool(svd_cfg["l2_normalize"]),
        random_state=random_state,
    )
    features = feat_bundle["features"]

    # 4. Sweep K-Means (k-means++) across k_range
    fixed_k = fixed_k_override if fixed_k_override is not None else clust_cfg.get("fixed_k")
    k_list = [int(fixed_k)] if fixed_k is not None else [int(k) for k in clust_cfg["k_range"]]

    top_k_words = int(topic_cfg["top_k_words"])
    sweep_rows: list[dict[str, Any]] = []
    models_by_k: dict[int, KMeans] = {}
    labels_by_k: dict[int, np.ndarray] = {}
    topics_by_k: dict[int, dict[int, dict[str, Any]]] = {}
    npmi_per_cluster_by_k: dict[int, dict[int, float]] = {}

    for k in k_list:
        t0 = time.time()
        km = KMeans(
            n_clusters=k,
            init=clust_cfg.get("init", "k-means++"),
            n_init=int(clust_cfg.get("n_init", 20)),
            max_iter=int(clust_cfg.get("max_iter", 300)),
            random_state=random_state,
        )
        labels = km.fit_predict(features)
        runtime_sec = round(time.time() - t0, 4)

        clust_metrics = evaluate_clustering(
            embeddings=features,
            labels=labels,
            inertia=float(km.inertia_),
            distance_metric=eval_cfg.get("silhouette_metric", "cosine"),
        )
        topics = extract_cluster_topics(
            texts=texts_cleaned,
            labels=labels,
            stop_words=unigram_sw,
            ngram_range=tuple(topic_cfg["ngram_range"]),
            min_df=int(topic_cfg["min_df"]),
            max_df=float(topic_cfg["max_df"]),
            min_corpus_df=int(topic_cfg.get("min_corpus_df", 3)),
            max_features=int(topic_cfg["max_features"]),
            top_k_words=top_k_words,
        )
        td = compute_topic_diversity(topics, top_k=top_k_words)
        npmi_avg, npmi_per_cluster = compute_topic_coherence_npmi(
            texts=texts_cleaned,
            topics=topics,
            top_k=top_k_words,
        )

        models_by_k[k] = km
        labels_by_k[k] = labels
        topics_by_k[k] = topics
        npmi_per_cluster_by_k[k] = npmi_per_cluster

        sweep_rows.append(
            {
                "k": k,
                "algorithm": clust_cfg.get("algorithm", "KMeans"),
                "init": clust_cfg.get("init", "k-means++"),
                "svd_components": feat_bundle["svd_components"],
                "svd_explained_variance_ratio": round(feat_bundle["explained_variance_ratio"], 4),
                **clust_metrics,
                "topic_diversity": td,
                "topic_coherence_npmi": npmi_avg,
                "runtime_sec": runtime_sec,
            }
        )

    metrics_df = pd.DataFrame(sweep_rows)
    metrics_df = score_and_select_best(
        metrics_df,
        target_min_td=float(eval_cfg.get("target_min_topic_diversity", 0.5)),
    )

    best_row = metrics_df[metrics_df["is_best"]].iloc[0]
    best_k = int(best_row["k"])
    best_model = models_by_k[best_k]
    best_labels = labels_by_k[best_k]
    best_topics = topics_by_k[best_k]
    best_npmi_map = npmi_per_cluster_by_k[best_k]

    # 5. Enrich best topics with size_pct, NPMI, and representative posts
    euclid_dist, cosine_sim = compute_centroid_distances(
        features=features,
        labels=best_labels,
        centroids=best_model.cluster_centers_,
    )
    n_rep = int(eval_cfg.get("representative_posts_per_cluster", 3))
    best_topics_rows: list[dict[str, Any]] = []
    best_topics_json: list[dict[str, Any]] = []

    for cid in sorted(best_topics):
        t_info = best_topics[cid]
        mask = np.where(best_labels == cid)[0]
        # Highest cosine similarity to centroid first
        ranked_indices = mask[np.argsort(-cosine_sim[mask])][:n_rep]
        rep_posts = [
            {
                "url": str(df.iloc[i]["url"]) if "url" in df.columns else "",
                "posted_at": str(df.iloc[i]["posted_at"]) if "posted_at" in df.columns else "",
                "cosine_sim_to_centroid": round(float(cosine_sim[i]), 4),
                "text": str(df.iloc[i]["text"]) if "text" in df.columns else str(df.iloc[i][text_col]),
            }
            for i in ranked_indices
        ]
        size_pct = round(100.0 * t_info["size"] / len(df), 2)
        cluster_npmi = best_npmi_map.get(cid, 0.0)
        short_label = f"C{cid}: " + ", ".join(t_info["keywords"][:5])

        best_topics_rows.append(
            {
                "cluster_id": cid,
                "topic_label": short_label,
                "size": t_info["size"],
                "size_pct": size_pct,
                "coherence_npmi": cluster_npmi,
                "top_keywords": t_info["keyword_string"],
                "representative_post_1": rep_posts[0]["text"] if rep_posts else "",
            }
        )
        best_topics_json.append(
            {
                "cluster_id": cid,
                "topic_label": short_label,
                "size": t_info["size"],
                "size_pct": size_pct,
                "coherence_npmi": cluster_npmi,
                "keywords": t_info["keywords"],
                "keywords_scored": t_info["keywords_scored"],
                "representative_posts": rep_posts,
            }
        )

    # 6. Clustered posts table + 2D projections (PCA & t-SNE)
    df_out = df.copy()
    label_map = {row["cluster_id"]: row["topic_label"] for row in best_topics_rows}
    df_out["cluster_id"] = best_labels
    df_out["topic_label"] = [label_map[int(c)] for c in best_labels]
    df_out["distance_to_centroid"] = np.round(euclid_dist, 4)
    df_out["cosine_sim_to_centroid"] = np.round(cosine_sim, 4)

    pca_variance_2d: list[float] = []
    if proj_cfg.get("compute_pca_2d", True):
        pca = PCA(n_components=2, random_state=random_state)
        coords_pca = pca.fit_transform(features)
        df_out["pca_x"] = np.round(coords_pca[:, 0], 5)
        df_out["pca_y"] = np.round(coords_pca[:, 1], 5)
        pca_variance_2d = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    if proj_cfg.get("compute_tsne_2d", True) and len(df_out) >= 10:
        perplexity = min(int(proj_cfg.get("tsne_perplexity", 30)), max(5, (len(df_out) - 1) // 3))
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        )
        coords_tsne = tsne.fit_transform(features)
        df_out["tsne_x"] = np.round(coords_tsne[:, 0], 5)
        df_out["tsne_y"] = np.round(coords_tsne[:, 1], 5)

    # 7. Weekly trends & 10% validation sample
    weekly_df = build_weekly_trends(df_out)
    val_df = build_validation_sample(
        df_out,
        ratio=float(eval_cfg.get("validation_sample_ratio", 0.1)),
        min_per_cluster=int(eval_cfg.get("validation_sample_min_per_cluster", 3)),
        random_state=random_state,
    )

    # 8. Write all JSON outputs
    metrics_json = results_dir / "baseline_metrics_by_k.json"
    topics_json = results_dir / "baseline_topics_best.json"
    topics_all_k_json = results_dir / "baseline_topics_all_k.json"
    posts_json = results_dir / "baseline_clustered_posts.json"
    weekly_json = results_dir / "baseline_weekly_trends.json"
    val_json = results_dir / "baseline_validation_sample_10pct.json"
    summary_json = results_dir / "baseline_summary.json"

    metrics_df.to_json(metrics_json, orient="records", force_ascii=False, indent=2)

    with open(topics_json, "w", encoding="utf-8") as f:
        json.dump(best_topics_json, f, indent=2, ensure_ascii=False)

    all_k_payload = {
        str(k): {
            "k": k,
            "topics": [
                {
                    "cluster_id": cid,
                    "size": t["size"],
                    "coherence_npmi": npmi_per_cluster_by_k[k].get(cid, 0.0),
                    "keywords": t["keywords"],
                }
                for cid, t in sorted(t_map.items())
            ],
        }
        for k, t_map in sorted(topics_by_k.items())
    }
    with open(topics_all_k_json, "w", encoding="utf-8") as f:
        json.dump(all_k_payload, f, indent=2, ensure_ascii=False)

    df_out.to_json(posts_json, orient="records", force_ascii=False, indent=2)
    weekly_df.to_json(weekly_json, orient="records", force_ascii=False, indent=2)
    val_df.to_json(val_json, orient="records", force_ascii=False, indent=2)

    # 9. Save model artifacts
    joblib.dump(feat_bundle["vectorizer"], saved_model_dir / "tfidf_vectorizer.joblib")
    joblib.dump(feat_bundle["svd"], saved_model_dir / "svd_model.joblib")
    if feat_bundle["normalizer"] is not None:
        joblib.dump(feat_bundle["normalizer"], saved_model_dir / "l2_normalizer.joblib")
    joblib.dump(best_model, saved_model_dir / f"kmeans_k{best_k}.joblib")

    total_elapsed = round(time.time() - t_start, 3)
    summary = {
        "experiment_name": proj_meta.get("experiment_name", "baseline_tfidf_svd_kmeans"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": total_elapsed,
        "dataset": {
            "input_csv": str(input_path.relative_to(REPO_ROOT)) if input_path.is_relative_to(REPO_ROOT) else str(input_path),
            "text_column_used": text_col,
            "n_posts": int(len(df_out)),
            "posted_at_min": str(df_out["posted_at"].min()) if "posted_at" in df_out.columns else None,
            "posted_at_max": str(df_out["posted_at"].max()) if "posted_at" in df_out.columns else None,
        },
        "features": {
            "tfidf_vocab_size": feat_bundle["vocab_size"],
            "ngram_range": tfidf_cfg["ngram_range"],
            "svd_components": feat_bundle["svd_components"],
            "svd_explained_variance_ratio": round(feat_bundle["explained_variance_ratio"], 4),
            "l2_normalized": bool(svd_cfg["l2_normalize"]),
            "pca_2d_explained_variance_ratio": pca_variance_2d,
        },
        "best_model": {
            "k": best_k,
            "algorithm": str(best_row["algorithm"]),
            "init": str(best_row["init"]),
            "silhouette_cosine": float(best_row["silhouette_cosine"]),
            "davies_bouldin": float(best_row["davies_bouldin"]),
            "calinski_harabasz": float(best_row["calinski_harabasz"]),
            "inertia": float(best_row["inertia"]),
            "intra_cluster_cosine": float(best_row["intra_cluster_cosine"]),
            "topic_diversity": float(best_row["topic_diversity"]),
            "topic_coherence_npmi": float(best_row["topic_coherence_npmi"]),
            "composite_score": float(best_row["composite_score"]),
            "min_cluster_size": int(best_row["min_cluster_size"]),
            "max_cluster_size": int(best_row["max_cluster_size"]),
            "balance_ratio": float(best_row["balance_ratio"]),
        },
        "config": config,
        "artifacts": {
            "metrics_by_k_json": str(metrics_json.relative_to(REPO_ROOT)),
            "topics_best_json": str(topics_json.relative_to(REPO_ROOT)),
            "topics_all_k_json": str(topics_all_k_json.relative_to(REPO_ROOT)),
            "clustered_posts_json": str(posts_json.relative_to(REPO_ROOT)),
            "weekly_trends_json": str(weekly_json.relative_to(REPO_ROOT)),
            "validation_sample_10pct_json": str(val_json.relative_to(REPO_ROOT)),
            "saved_model_dir": str(saved_model_dir.relative_to(REPO_ROOT)),
        },
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified baseline clustering pipeline.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to TOML config file.")
    parser.add_argument("--input", type=str, default=None, help="Optional override for input CSV path.")
    parser.add_argument("--k", type=int, default=None, help="Optional fixed number of clusters k.")
    parser.add_argument("--results-dir", type=str, default=None, help="Optional override for results directory.")
    args = parser.parse_args()

    config = load_config(resolve_path(args.config))
    summary = run_baseline(
        config=config,
        input_override=args.input,
        fixed_k_override=args.k,
        results_dir_override=args.results_dir,
    )

    best = summary["best_model"]
    print(f"Baseline completed in {summary['elapsed_sec']}s on {summary['dataset']['n_posts']} posts.")
    print(
        f"TF-IDF vocab={summary['features']['tfidf_vocab_size']} | "
        f"SVD({summary['features']['svd_components']}) explained_var={summary['features']['svd_explained_variance_ratio']}"
    )
    print(
        f"Best k={best['k']} | Sil(cos)={best['silhouette_cosine']} | DBI={best['davies_bouldin']} | "
        f"CH={best['calinski_harabasz']} | TD={best['topic_diversity']} | NPMI={best['topic_coherence_npmi']}"
    )
    print(f"Outputs written to: {summary['artifacts']['metrics_by_k_json']} (+ JSON artifacts)")


if __name__ == "__main__":
    main()
