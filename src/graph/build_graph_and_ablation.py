"""
Graph Mining & Ablation Study (M1 -> M4) for Anomalous Coordinated Review Detection.

Pipeline:
  1. Load Silver Parquet (`data/silver/amazon/reviews_silver.parquet`), filter to dense core:
     Products >= 2 reviews & Users >= 2 reviews (~49,716 reviews).
  2. Inject 8 synthetic coordinated spam clusters (ground truth saved to `ground_truth_spam_users.json`).
  3. Extract modular features (TF-IDF for M2 text similarity; VADER inconsistency score for M4).
  4. Project User-Product bipartite graph -> User-User co-review graph (skip mega-products > 200 reviews).
  5. Build 4 weighted graphs & run Louvain community detection for Ablation Study:
       - M1 (Interaction)         : co-review strength (shared products & Jaccard)
       - M2 (+ Text)              : M1 + TF-IDF Cosine Similarity
       - M3 (+ Time)              : M2 + Temporal proximity exp(-dt / 7 days)
       - M4 (Proposed/+Inconsist) : M3 + Sentiment-Rating Inconsistency Score
  6. Compute Community Anomaly Score, evaluate Precision@K, Recall@K, PR-AUC against synthetic ground truth.
  7. Export ablation_results.json, ablation_summary.md, top_suspicious_communities.json, PNG charts,
     upload results to MinIO bucket `gold` (`gold/graph/`), and stage handover folder.

Usage:
  uv run python src/graph/build_graph_and_ablation.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from collections import defaultdict
from pathlib import Path

import boto3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from scipy import sparse
from sklearn.metrics import average_precision_score, precision_recall_curve

from features import load_or_compute_features
from synthetic_spam import inject_synthetic_spam

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("graph_ablation")
sns.set_theme(style="whitegrid", palette="muted")

TAU_SECONDS = 7.0 * 86400.0  # 7 days temporal decay constant


def filter_dense_core(df: pd.DataFrame) -> pd.DataFrame:
    """Filter Silver data to Products >= 2 reviews & Users >= 2 reviews."""
    p_cnt = df.groupby("product_id").size()
    df_p2 = df[df["product_id"].isin(p_cnt[p_cnt >= 2].index)]
    u_cnt = df_p2.groupby("user_id").size()
    df_core = df_p2[df_p2["user_id"].isin(u_cnt[u_cnt >= 2].index)].reset_index(drop=True)
    logger.info(
        "Dense core (Product>=2 & User>=2): %d reviews | %d users | %d products",
        len(df_core),
        df_core["user_id"].nunique(),
        df_core["product_id"].nunique(),
    )
    return df_core


def project_user_user_edges(
    df: pd.DataFrame,
    text_repr: sparse.csr_matrix | np.ndarray,
    inconsistency: np.ndarray,
    max_product_degree: int = 200,
) -> tuple[dict[tuple[str, str], list[float]], dict[str, int], dict[str, float]]:
    """
    Project User-Product bipartite graph to User-User edges with vectorized per-product
    computation of shared_count, text cosine similarity, temporal proximity, and inconsistency.
    Returns:
      - edge_acc[(u, v)] = [shared_count, cos_sim_sum, time_prox_sum, incons_sum]
      - user_prod_deg[u] = number of distinct products reviewed by u
      - user_avg_inc[u]  = mean inconsistency_score of u's reviews
    """
    logger.info("Projecting User-Product -> User-User graph (max_product_degree=%d)...", max_product_degree)
    user_prod_deg = df.groupby("user_id")["product_id"].nunique().to_dict()
    user_avg_inc = (
        pd.DataFrame({"user_id": df["user_id"], "inc": inconsistency})
        .groupby("user_id")["inc"]
        .mean()
        .to_dict()
    )

    edge_acc: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    skipped_mega = 0
    processed_prods = 0
    is_sparse = sparse.issparse(text_repr)

    # Deduplicate (product_id, user_id) keeping first review per product-user pair
    dedup_idx = df.drop_duplicates(subset=["product_id", "user_id"], keep="first").index.to_numpy()
    sub_df = df.loc[dedup_idx, ["product_id", "user_id", "review_timestamp"]]

    for pid, grp in sub_df.groupby("product_id", sort=False):
        n = len(grp)
        if n < 2:
            continue
        if n > max_product_degree:
            skipped_mega += 1
            continue

        processed_prods += 1
        row_indices = grp.index.to_numpy()
        users = grp["user_id"].to_numpy()
        times = grp["review_timestamp"].to_numpy(dtype=np.float64)
        incs = inconsistency[row_indices].astype(np.float64)

        # Pairwise cosine similarity via matrix product
        X_p = text_repr[row_indices]
        if is_sparse:
            sim_mat = (X_p @ X_p.T).toarray()
        else:
            sim_mat = X_p @ X_p.T

        # Pairwise temporal proximity exp(-|dt| / tau)
        dt_mat = np.abs(times[:, None] - times[None, :])
        time_mat = np.exp(-dt_mat / TAU_SECONDS)

        # Pairwise mean inconsistency
        inc_mat = 0.5 * (incs[:, None] + incs[None, :])

        # Extract upper triangle indices (i < j)
        iu, ju = np.triu_indices(n, k=1)
        for i, j in zip(iu, ju):
            u, v = users[i], users[j]
            key = (u, v) if u < v else (v, u)
            acc = edge_acc[key]
            acc[0] += 1.0
            acc[1] += float(np.clip(sim_mat[i, j], 0.0, 1.0))
            acc[2] += float(time_mat[i, j])
            acc[3] += float(inc_mat[i, j])

    logger.info(
        "Projection complete: processed %d products (skipped %d mega-products > %d) -> %d User-User edges.",
        processed_prods,
        skipped_mega,
        max_product_degree,
        len(edge_acc),
    )
    return edge_acc, user_prod_deg, user_avg_inc


def build_weighted_graph(
    edge_acc: dict[tuple[str, str], list[float]],
    user_prod_deg: dict[str, int],
) -> nx.Graph:
    """Build single User-User NetworkX graph storing all 4 ablation edge weights & raw edge signals."""
    G = nx.Graph()
    for (u, v), (cnt, cos_sum, time_sum, inc_sum) in edge_acc.items():
        deg_u = user_prod_deg.get(u, 1)
        deg_v = user_prod_deg.get(v, 1)
        jaccard = cnt / max(1.0, (deg_u + deg_v - cnt))
        avg_cos = cos_sum / cnt
        avg_time = time_sum / cnt
        avg_inc = inc_sum / cnt

        # 4 Ablation Edge Weights (progressive enrichment M1 -> M2 -> M3 -> M4)
        w_m1 = cnt * (0.5 + jaccard)
        w_m2 = w_m1 * (0.15 + avg_cos)
        w_m3 = w_m2 * (0.15 + avg_time)
        w_m4 = w_m3 * (0.15 + avg_inc)

        G.add_edge(
            u,
            v,
            shared=cnt,
            avg_cos=avg_cos,
            avg_time=avg_time,
            avg_inc=avg_inc,
            w_m1=w_m1,
            w_m2=w_m2,
            w_m3=w_m3,
            w_m4=w_m4,
        )

    logger.info("User-User Graph built: %d nodes, %d edges.", G.number_of_nodes(), G.number_of_edges())
    return G


def run_louvain_and_evaluate(
    G: nx.Graph,
    model_name: str,
    weight_attr: str,
    user_avg_inc: dict[str, float],
    spam_users: set[str],
    all_users: list[str],
    min_comm_size: int = 5,
    seed: int = 42,
) -> tuple[dict, list[dict], np.ndarray]:
    """
    Run Louvain on `G` with `weight_attr`, score communities using only signals available
    to `model_name` (fair ablation), and compute Precision@K, Recall@K, and PR-AUC.
    """
    logger.info("[%s] Running Louvain community detection (weight=%s)...", model_name, weight_attr)
    communities = nx.community.louvain_communities(G, weight=weight_attr, resolution=1.2, seed=seed)

    comm_records = []
    user_scores: dict[str, float] = {}

    for c_id, nodes in enumerate(communities):
        size = len(nodes)
        if size < min_comm_size:
            for u in nodes:
                user_scores[u] = 0.0
            continue

        sub = G.subgraph(nodes)
        m_edges = sub.number_of_edges()
        density = (2.0 * m_edges) / (size * (size - 1)) if size > 1 else 0.0

        if m_edges > 0:
            cos_vals = [d["avg_cos"] for _, _, d in sub.edges(data=True)]
            time_vals = [d["avg_time"] for _, _, d in sub.edges(data=True)]
            mean_cos = float(np.mean(cos_vals))
            mean_time = float(np.mean(time_vals))
        else:
            mean_cos = 0.0
            mean_time = 0.0

        mean_inc = float(np.mean([user_avg_inc.get(u, 0.0) for u in nodes]))

        # Ablation-consistent Community Anomaly Score
        if model_name == "M1":
            score = density
        elif model_name == "M2":
            score = 0.35 * density + 0.65 * mean_cos
        elif model_name == "M3":
            score = 0.25 * density + 0.35 * mean_cos + 0.40 * mean_time
        else:  # M4 (Proposed)
            score = 0.15 * density + 0.25 * mean_cos + 0.30 * mean_time + 0.30 * mean_inc

        n_spam = sum(1 for u in nodes if u in spam_users)
        comm_records.append(
            {
                "community_id": c_id,
                "size": size,
                "edges": m_edges,
                "density": round(density, 4),
                "mean_text_sim": round(mean_cos, 4),
                "mean_time_prox": round(mean_time, 4),
                "mean_inconsistency": round(mean_inc, 4),
                "anomaly_score": round(score, 4),
                "spam_users_in_comm": n_spam,
                "spam_purity": round(n_spam / size, 4),
                "users": sorted(nodes),
            }
        )
        for u in nodes:
            user_scores[u] = score

    comm_records.sort(key=lambda r: (-r["anomaly_score"], -r["size"]))

    # User-level evaluation across all users in G
    y_true = np.array([1 if u in spam_users else 0 for u in all_users], dtype=np.int32)
    y_score = np.array([user_scores.get(u, 0.0) for u in all_users], dtype=np.float64)

    pr_auc = float(average_precision_score(y_true, y_score))
    order = np.argsort(-y_score, kind="mergesort")
    total_spam = int(y_true.sum())

    metrics_at_k = {}
    for k in (100, 150, 200):
        top_k = y_true[order[:k]]
        hits = int(top_k.sum())
        metrics_at_k[f"P@{k}"] = round(hits / k, 4)
        metrics_at_k[f"R@{k}"] = round(hits / total_spam, 4) if total_spam else 0.0

    # Top-8 communities hit rate (since 8 synthetic clusters were injected)
    top8_comms = comm_records[:8]
    top8_spam = sum(c["spam_users_in_comm"] for c in top8_comms)
    top8_total = sum(c["size"] for c in top8_comms)

    result = {
        "model": model_name,
        "num_communities_total": len(communities),
        "num_communities_ge5": len(comm_records),
        "PR_AUC": round(pr_auc, 4),
        **metrics_at_k,
        "Top8_Comm_Precision": round(top8_spam / top8_total, 4) if top8_total else 0.0,
        "Top8_Comm_Recall": round(top8_spam / total_spam, 4) if total_spam else 0.0,
        "Top8_Spam_Users_Found": top8_spam,
        "Total_GroundTruth_Spam_Users": total_spam,
    }
    logger.info("[%s] Metrics: %s", model_name, result)
    return result, comm_records, y_score


def plot_ablation_comparison(
    results: list[dict],
    y_true: np.ndarray,
    scores_by_model: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    # Left: Grouped bar chart (PR-AUC, P@150, R@150, Top8_Comm_Precision)
    models = [r["model"] for r in results]
    metric_keys = ["PR_AUC", "P@150", "R@150", "Top8_Comm_Precision"]
    metric_labels = ["PR-AUC", "Precision@150", "Recall@150", "Top-8 Comm Prec"]
    x = np.arange(len(models))
    width = 0.19
    palette = ["#4c72b0", "#55a868", "#dd8452", "#c44e52"]

    for idx, (m_key, m_lbl, color) in enumerate(zip(metric_keys, metric_labels, palette)):
        vals = [r[m_key] for r in results]
        bars = axes[0].bar(x + (idx - 1.5) * width, vals, width, label=m_lbl, color=color, edgecolor="#333", linewidth=0.5)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["M1\n(Interaction)", "M2\n(+Text)", "M3\n(+Time)", "M4\n(+Inconsist.)"])
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Ablation Study: M1 vs M2 vs M3 vs M4", fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Right: Precision-Recall Curves
    pr_colors = {"M1": "#7f7f7f", "M2": "#4c72b0", "M3": "#dd8452", "M4": "#c44e52"}
    for r in results:
        m = r["model"]
        prec, rec, _ = precision_recall_curve(y_true, scores_by_model[m])
        axes[1].plot(rec, prec, label=f"{m} (PR-AUC = {r['PR_AUC']:.4f})", linewidth=2.2, color=pr_colors[m])

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("User-Level Precision-Recall Curves (Louvain Ranking)", fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved ablation comparison chart to %s", out_path)


def plot_top_communities(
    G: nx.Graph,
    top_comms: list[dict],
    spam_users: set[str],
    out_path: Path,
) -> None:
    """Visualize Top-4 suspicious communities detected by M4 (Proposed)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes_flat = axes.flatten()

    for idx, ax in enumerate(axes_flat):
        if idx >= len(top_comms):
            ax.axis("off")
            continue
        c = top_comms[idx]
        nodes = c["users"][:40]  # cap display at 40 nodes for readability
        sub = G.subgraph(nodes)
        pos = nx.spring_layout(sub, seed=42, k=0.45)

        node_colors = ["#d9534f" if u in spam_users else "#4c72b0" for u in sub.nodes()]
        nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.25, edge_color="#888888", width=0.8)
        nx.draw_networkx_nodes(sub, pos, ax=ax, node_color=node_colors, node_size=90, edgecolors="#222", linewidths=0.5)

        ax.set_title(
            f"Rank #{idx + 1} | Size={c['size']} | Score={c['anomaly_score']:.3f}\n"
            f"Dens={c['density']:.2f} | Text={c['mean_text_sim']:.2f} | Time={c['mean_time_prox']:.2f} | Incons={c['mean_inconsistency']:.2f} | Purity={c['spam_purity']:.0%}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(
        "Top-4 Suspicious Communities Detected by M4 (Red = Synthetic Coordinated Spam, Blue = Organic Users)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved top suspicious communities visualization to %s", out_path)


def write_ablation_markdown(
    results: list[dict],
    graph_stats: dict,
    gt: dict,
    top_m4: list[dict],
    out_md: Path,
) -> None:
    rows_md = "\n".join(
        f"| **{r['model']}** | {r['PR_AUC']:.4f} | {r['P@100']:.4f} | {r['P@150']:.4f} | {r['R@150']:.4f} | {r['P@200']:.4f} | {r['Top8_Comm_Precision']:.4f} | {r['Top8_Comm_Recall']:.4f} ({r['Top8_Spam_Users_Found']}/{r['Total_GroundTruth_Spam_Users']}) |"
        for r in results
    )

    top_comm_rows = "\n".join(
        f"| #{i + 1} | {c['size']} | {c['edges']} | {c['density']:.3f} | {c['mean_text_sim']:.3f} | {c['mean_time_prox']:.3f} | {c['mean_inconsistency']:.3f} | **{c['anomaly_score']:.4f}** | {c['spam_users_in_comm']}/{c['size']} ({c['spam_purity']:.0%}) |"
        for i, c in enumerate(top_m4[:10])
    )

    md = f"""# Kết quả Graph Mining & Ablation Study (M1 – M4)

## 1. Cấu hình dữ liệu & Đồ thị User–User
- **Tập đầu vào:** `data/silver/amazon/reviews_silver.parquet` lọc lõi dày **Product >= 2 & User >= 2** (`{graph_stats['core_reviews']:,}` reviews gốc).
- **Tập kiểm định Synthetic Coordinated Spam:** bơm **{gt['num_clusters']} cụm spam giả lập** (**{gt['total_spam_users']} users ảo**, **{gt['total_spam_reviews']} reviews**, mỗi cụm 15–25 users đánh giá chung 3–5 sản phẩm trong 1–3 ngày với nội dung tương đồng cao và mâu thuẫn cảm xúc–sao).
- **Đồ thị chiếu User–User:** **{graph_stats['uu_nodes']:,} nodes**, **{graph_stats['uu_edges']:,} edges** (bỏ qua sản phẩm > 200 reviews để tránh nổ cạnh).
- **Đặc trưng nhanh (dạng module thay thế được bằng SBERT sau này):** TF-IDF (`max_features=15000, sublinear_tf=True`) + VADER `inconsistency_score`.

---

## 2. Bảng So sánh Ablation Study (M1 vs M2 vs M3 vs M4)

| Cấu hình | PR-AUC | P@100 | P@150 | R@150 | P@200 | Top-8 Comm Prec | Top-8 Comm Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
{rows_md}

- **M1 (Interaction):** Chỉ dùng số sản phẩm chung & Jaccard + mật độ cạnh nội bộ.
- **M2 (+ Text):** Bổ sung Cosine Similarity (TF-IDF) giữa các review chung sản phẩm.
- **M3 (+ Time):** Bổ sung độ gần thời gian $\\exp(-\\Delta t / 7\\text{{ ngày}})$.
- **M4 (Proposed = + Inconsistency):** Bổ sung điểm mâu thuẫn cảm xúc–sao (`inconsistency_score`).

![Ablation Study Comparison](01_ablation_comparison.png)

---

## 3. Top-10 Cộng đồng Đáng ngờ nhất theo M4 (Proposed)

| Rank | Users | Edges | Density | Mean Text Sim | Mean Time Prox | Mean Inconsist. | Anomaly Score | Ground-Truth Spam |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{top_comm_rows}

![Top Suspicious Communities](02_top_suspicious_communities.png)
"""
    out_md.write_text(md, encoding="utf-8")
    logger.info("Saved ablation summary report to %s", out_md)


def upload_graph_outputs_to_minio(out_dir: Path, bucket: str = "gold", prefix: str = "graph") -> list[tuple[str, float]]:
    load_dotenv()
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("MINIO_ENDPOINT", "http://localhost:9000"),
        aws_access_key_id=os.getenv("MINIO_ROOT_USER", "minioadmin"),
        aws_secret_access_key=os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123"),
        region_name="us-east-1",
    )
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)

    uploaded = []
    for fpath in sorted(out_dir.glob("*")):
        if not fpath.is_file():
            continue
        key = f"{prefix}/{fpath.name}"
        s3.upload_file(str(fpath), bucket, key)
        size_mb = round(fpath.stat().st_size / (1024 * 1024), 3)
        uploaded.append((key, size_mb))
        logger.info("Uploaded %s -> s3://%s/%s (%.3f MB)", fpath.name, bucket, key, size_mb)
    return uploaded


def stage_handover_folder(handover_dir: Path) -> None:
    """Package silver_amazon, eda, and graph outputs into a clean handover folder."""
    if handover_dir.exists():
        shutil.rmtree(handover_dir)
    handover_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(Path("data/silver/amazon"), handover_dir / "silver_amazon")
    shutil.copytree(Path("outputs/eda"), handover_dir / "eda")
    shutil.copytree(Path("outputs/graph"), handover_dir / "graph")
    logger.info("Staged handover package at %s", handover_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Graph Mining & Ablation Study (M1-M4).")
    parser.add_argument("--input", type=Path, default=Path("data/silver/amazon/reviews_silver.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/graph"))
    parser.add_argument("--handover-dir", type=Path, default=Path("outputs/handover/WebMining_Handover_2026-12-14"))
    parser.add_argument("--sbert-embeddings", type=Path, default=None, help="Optional .npy SBERT embeddings from NLP team")
    parser.add_argument("--sbert-inconsistency", type=Path, default=None, help="Optional .parquet SBERT inconsistency from NLP team")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & filter dense core
    df_silver = pd.read_parquet(args.input)
    df_core = filter_dense_core(df_silver)

    # 2. Inject 8 synthetic coordinated spam clusters
    gt_path = args.out_dir / "ground_truth_spam_users.json"
    df_aug, gt = inject_synthetic_spam(df_core, num_clusters=8, seed=args.seed, ground_truth_out=gt_path)
    spam_users = set(gt["spam_user_ids"])

    # 3. Modular features (TF-IDF + VADER, or drop-in SBERT)
    text_repr, inconsistency = load_or_compute_features(
        df_aug,
        sbert_embeddings_path=args.sbert_embeddings,
        sbert_inconsistency_path=args.sbert_inconsistency,
    )

    # 4. Project User-Product -> User-User graph
    edge_acc, user_prod_deg, user_avg_inc = project_user_user_edges(df_aug, text_repr, inconsistency, max_product_degree=200)
    G = build_weighted_graph(edge_acc, user_prod_deg)

    all_users = sorted(G.nodes())
    y_true = np.array([1 if u in spam_users else 0 for u in all_users], dtype=np.int32)

    # 5. Run Louvain & evaluate M1..M4
    configs = [
        ("M1", "w_m1"),
        ("M2", "w_m2"),
        ("M3", "w_m3"),
        ("M4", "w_m4"),
    ]
    results = []
    scores_by_model: dict[str, np.ndarray] = {}
    comms_by_model: dict[str, list[dict]] = {}

    for model_name, w_attr in configs:
        res, comms, y_score = run_louvain_and_evaluate(
            G=G,
            model_name=model_name,
            weight_attr=w_attr,
            user_avg_inc=user_avg_inc,
            spam_users=spam_users,
            all_users=all_users,
            min_comm_size=5,
            seed=args.seed,
        )
        results.append(res)
        scores_by_model[model_name] = y_score
        comms_by_model[model_name] = comms

    # 6. Save results & charts
    graph_stats = {
        "core_reviews": int(len(df_core)),
        "augmented_reviews": int(len(df_aug)),
        "uu_nodes": int(G.number_of_nodes()),
        "uu_edges": int(G.number_of_edges()),
    }
    ablation_payload = {
        "graph_stats": graph_stats,
        "ground_truth_summary": {
            "num_clusters": gt["num_clusters"],
            "total_spam_users": gt["total_spam_users"],
            "total_spam_reviews": gt["total_spam_reviews"],
        },
        "ablation_results": results,
    }
    (args.out_dir / "ablation_results.json").write_text(json.dumps(ablation_payload, indent=2), encoding="utf-8")

    # Save Top-15 suspicious communities from M4 (with sample reviews for inspection)
    top15_m4 = comms_by_model["M4"][:15]
    top15_export = []
    for rank, c in enumerate(top15_m4, start=1):
        sample_revs = (
            df_aug[df_aug["user_id"].isin(c["users"])][["user_id", "product_id", "star_rating", "review_content"]]
            .head(5)
            .to_dict(orient="records")
        )
        top15_export.append({"rank": rank, **{k: v for k, v in c.items() if k != "users"}, "sample_users": c["users"][:10], "sample_reviews": sample_revs})
    (args.out_dir / "top_suspicious_communities.json").write_text(json.dumps(top15_export, indent=2), encoding="utf-8")

    plot_ablation_comparison(results, y_true, scores_by_model, args.out_dir / "01_ablation_comparison.png")
    plot_top_communities(G, top15_m4, spam_users, args.out_dir / "02_top_suspicious_communities.png")
    write_ablation_markdown(results, graph_stats, gt, top15_m4, args.out_dir / "ablation_summary.md")

    # 7. Upload to MinIO `gold/graph/`
    uploaded = upload_graph_outputs_to_minio(args.out_dir, bucket="gold", prefix="graph")

    # 8. Stage handover package
    stage_handover_folder(args.handover_dir)

    print("=== FINAL ABLATION RESULTS ===")
    print(json.dumps(ablation_payload, indent=2))
    print("=== MINIO GOLD UPLOADED ===")
    print(uploaded)


if __name__ == "__main__":
    main()
