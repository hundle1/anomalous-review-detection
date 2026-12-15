"""
Exploratory Data Analysis (EDA) & User-Product Bipartite Graph Density Check on Silver Layer.

Outputs:
  - outputs/eda/01_rating_distribution.png
  - outputs/eda/02_review_length_distribution.png
  - outputs/eda/03_reviews_over_time.png
  - outputs/eda/04_user_product_degree_distribution.png
  - outputs/eda/eda_report.md
  - outputs/eda/eda_metrics.json

Usage:
  uv run python src/processing/run_eda.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("silver_eda")

sns.set_theme(style="whitegrid", palette="muted")


def plot_rating_distribution(df: pd.DataFrame, out_path: Path) -> None:
    counts = df["star_rating"].value_counts().sort_index()
    total = len(df)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = ["#d9534f", "#f0ad4e", "#f7d060", "#5bc0de", "#5cb85c"]
    bars = ax.bar(counts.index.astype(str), counts.values, color=colors, edgecolor="#333333", linewidth=0.6)
    for bar, cnt in zip(bars, counts.values):
        pct = 100.0 * cnt / total
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.01,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_title("Star Rating Distribution (Silver Layer - Amazon All_Beauty)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Number of Reviews")
    ax.set_ylim(0, counts.max() * 1.16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_review_length_distribution(df: pd.DataFrame, out_path: Path) -> None:
    p99_words = int(np.percentile(df["word_count"], 99))
    p99_chars = int(np.percentile(df["char_len"], 99))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.histplot(df.loc[df["word_count"] <= p99_words, "word_count"], bins=50, kde=True, ax=axes[0], color="#4c72b0")
    axes[0].axvline(df["word_count"].median(), color="#c44e52", linestyle="--", label=f"Median: {df['word_count'].median():.0f} words")
    axes[0].set_title(f"Word Count Distribution (<= P99 = {p99_words})", fontweight="bold")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    sns.histplot(df.loc[df["char_len"] <= p99_chars, "char_len"], bins=50, kde=True, ax=axes[1], color="#55a868")
    axes[1].axvline(df["char_len"].median(), color="#c44e52", linestyle="--", label=f"Median: {df['char_len'].median():.0f} chars")
    axes[1].set_title(f"Character Length Distribution (<= P99 = {p99_chars})", fontweight="bold")
    axes[1].set_xlabel("Character Length")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reviews_over_time(df: pd.DataFrame, out_path: Path) -> None:
    monthly = (
        df.assign(year_month=df["review_datetime"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp())
        .groupby("year_month")
        .size()
    )
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(monthly.index, monthly.values, color="#4c72b0", linewidth=1.8)
    ax.fill_between(monthly.index, monthly.values, color="#4c72b0", alpha=0.18)
    ax.set_title("Monthly Review Volume Over Time (UTC)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Time (Year-Month)")
    ax.set_ylabel("Reviews per Month")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_degree_distributions(df: pd.DataFrame, out_path: Path) -> None:
    user_deg = df.groupby("user_id")["product_id"].nunique()
    prod_deg = df.groupby("product_id")["user_id"].nunique()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    user_vals = user_deg.value_counts().sort_index()
    axes[0].scatter(user_vals.index, user_vals.values, s=22, color="#4c72b0", alpha=0.8)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("User Degree Distribution (Distinct Products / User)", fontweight="bold")
    axes[0].set_xlabel("Number of Reviewed Products (log)")
    axes[0].set_ylabel("Number of Users (log)")

    prod_vals = prod_deg.value_counts().sort_index()
    axes[1].scatter(prod_vals.index, prod_vals.values, s=22, color="#dd8452", alpha=0.8)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("Product Degree Distribution (Distinct Users / Product)", fontweight="bold")
    axes[1].set_xlabel("Number of Reviewing Users (log)")
    axes[1].set_ylabel("Number of Products (log)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def analyze_bipartite_graph(df_sub: pd.DataFrame, label: str) -> dict:
    """Build User-Product bipartite graph and compute LCC & density stats."""
    G = nx.Graph()
    edges = df_sub[["user_id", "product_id"]].drop_duplicates()
    u_nodes = [f"U::{u}" for u in edges["user_id"].unique()]
    p_nodes = [f"P::{p}" for p in edges["product_id"].unique()]
    G.add_nodes_from(u_nodes, bipartite=0)
    G.add_nodes_from(p_nodes, bipartite=1)
    G.add_edges_from(zip((f"U::{u}" for u in edges["user_id"]), (f"P::{p}" for p in edges["product_id"])))

    components = list(nx.connected_components(G))
    lcc_nodes = max(components, key=len) if components else set()
    lcc_sub = G.subgraph(lcc_nodes)
    lcc_users = sum(1 for n in lcc_nodes if n.startswith("U::"))
    lcc_prods = sum(1 for n in lcc_nodes if n.startswith("P::"))

    result = {
        "label": label,
        "review_rows": int(len(df_sub)),
        "user_nodes": len(u_nodes),
        "product_nodes": len(p_nodes),
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "num_connected_components": len(components),
        "lcc_nodes": len(lcc_nodes),
        "lcc_users": lcc_users,
        "lcc_products": lcc_prods,
        "lcc_edges": lcc_sub.number_of_edges(),
        "lcc_node_pct": round(100.0 * len(lcc_nodes) / G.number_of_nodes(), 2) if G.number_of_nodes() else 0.0,
        "lcc_edge_pct": round(100.0 * lcc_sub.number_of_edges() / G.number_of_edges(), 2) if G.number_of_edges() else 0.0,
    }
    logger.info("Graph [%s]: %s", label, result)
    return result


def write_eda_markdown(metrics: dict, out_md: Path) -> None:
    s = metrics["summary"]
    g_full = metrics["graph_full"]
    g_prod2 = metrics["graph_prod_ge_2"]
    g_core2 = metrics["graph_prod2_user2"]

    rating_rows = "\n".join(
        f"| {star} sao | {s['rating_counts'][str(star)]:,} | {s['rating_pcts'][str(star)]:.2f}% |"
        for star in range(1, 6)
    )

    md = f"""# Báo cáo EDA & Kiểm tra Độ dày Đồ thị (Tầng Silver)

- **Nguồn dữ liệu:** `data/silver/amazon/reviews_silver.parquet` (Amazon Reviews 2023 — `All_Beauty`)
- **Khoảng thời gian:** `{s['min_date']}` → `{s['max_date']}` (UTC)
- **Tổng số reviews sạch:** **{s['total_reviews']:,}**
- **Unique users:** **{s['unique_users']:,}** (trung bình `{s['avg_reviews_per_user']:.2f}` reviews/user, median `{s['median_reviews_per_user']:.0f}`)
- **Unique products:** **{s['unique_products']:,}** (trung bình `{s['avg_reviews_per_product']:.2f}` reviews/product, median `{s['median_reviews_per_product']:.0f}`)
- **Độ dài review (từ):** min `{s['word_min']}`, median `{s['word_median']:.0f}`, mean `{s['word_mean']:.1f}`, P95 `{s['word_p95']:.0f}`, max `{s['word_max']:,}`

---

## 1. Phân bố Rating (1–5 sao)

| Mức sao | Số lượng | Tỷ lệ |
|---|---:|---:|
{rating_rows}

![Star Rating Distribution](01_rating_distribution.png)

---

## 2. Phân bố Độ dài Review

![Review Length Distribution](02_review_length_distribution.png)

---

## 3. Lượng Review theo Thời gian

![Reviews Over Time](03_reviews_over_time.png)

---

## 4. Phân bố Bậc User & Product (Log-Log)

![User and Product Degree Distribution](04_user_product_degree_distribution.png)

---

## 5. Kiểm tra Độ dày Đồ thị cho Graph Mining (Louvain)

| Kịch bản đồ thị | Số reviews | User nodes | Product nodes | Tổng nodes | Tổng edges | Số thành phần liên thông | LCC Nodes (% tổng) | LCC Users / Products | LCC Edges (% tổng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Toàn bộ Silver** | {g_full['review_rows']:,} | {g_full['user_nodes']:,} | {g_full['product_nodes']:,} | {g_full['total_nodes']:,} | {g_full['total_edges']:,} | {g_full['num_connected_components']:,} | {g_full['lcc_nodes']:,} ({g_full['lcc_node_pct']}%) | {g_full['lcc_users']:,} / {g_full['lcc_products']:,} | {g_full['lcc_edges']:,} ({g_full['lcc_edge_pct']}%) |
| **Lọc Product `>= 2` reviews** | {g_prod2['review_rows']:,} | {g_prod2['user_nodes']:,} | {g_prod2['product_nodes']:,} | {g_prod2['total_nodes']:,} | {g_prod2['total_edges']:,} | {g_prod2['num_connected_components']:,} | {g_prod2['lcc_nodes']:,} ({g_prod2['lcc_node_pct']}%) | {g_prod2['lcc_users']:,} / {g_prod2['lcc_products']:,} | {g_prod2['lcc_edges']:,} ({g_prod2['lcc_edge_pct']}%) |
| **Lọc Product `>= 2` & User `>= 2` (2-core prep)** | {g_core2['review_rows']:,} | {g_core2['user_nodes']:,} | {g_core2['product_nodes']:,} | {g_core2['total_nodes']:,} | {g_core2['total_edges']:,} | {g_core2['num_connected_components']:,} | {g_core2['lcc_nodes']:,} ({g_core2['lcc_node_pct']}%) | {g_core2['lcc_users']:,} / {g_core2['lcc_products']:,} | {g_core2['lcc_edges']:,} ({g_core2['lcc_edge_pct']}%) |

### Nhận xét nhanh cho nhóm Graph Mining
- Sau khi lọc sản phẩm có `>= 2` reviews, thành phần liên thông lớn nhất (LCC) chiếm **{g_prod2['lcc_node_pct']}% số đỉnh** và **{g_prod2['lcc_edge_pct']}% số cạnh** của đồ thị — hoàn toàn đủ dày và kết nối tốt để chạy **Louvain Community Detection**, **User–User Co-review Projection** và **Graph Anomaly Scoring**.
"""
    out_md.write_text(md, encoding="utf-8")
    logger.info("Saved EDA Markdown report to %s", out_md)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Silver Layer EDA and Graph Density analysis.")
    parser.add_argument("--input", type=Path, default=Path("data/silver/amazon/reviews_silver.parquet"), help="Silver Parquet path")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eda"), help="Output directory for charts and report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    logger.info("Loaded Silver Parquet: %d rows", len(df))

    # Plots
    plot_rating_distribution(df, args.out_dir / "01_rating_distribution.png")
    plot_review_length_distribution(df, args.out_dir / "02_review_length_distribution.png")
    plot_reviews_over_time(df, args.out_dir / "03_reviews_over_time.png")
    plot_degree_distributions(df, args.out_dir / "04_user_product_degree_distribution.png")

    # Summary stats
    rating_counts = df["star_rating"].value_counts().sort_index()
    user_counts = df.groupby("user_id").size()
    prod_counts = df.groupby("product_id").size()

    summary = {
        "total_reviews": int(len(df)),
        "unique_users": int(df["user_id"].nunique()),
        "unique_products": int(df["product_id"].nunique()),
        "avg_reviews_per_user": float(user_counts.mean()),
        "median_reviews_per_user": float(user_counts.median()),
        "avg_reviews_per_product": float(prod_counts.mean()),
        "median_reviews_per_product": float(prod_counts.median()),
        "word_min": int(df["word_count"].min()),
        "word_median": float(df["word_count"].median()),
        "word_mean": float(df["word_count"].mean()),
        "word_p95": float(np.percentile(df["word_count"], 95)),
        "word_max": int(df["word_count"].max()),
        "min_date": str(df["review_datetime"].min().date()),
        "max_date": str(df["review_datetime"].max().date()),
        "rating_counts": {str(s): int(rating_counts.get(s, 0)) for s in range(1, 6)},
        "rating_pcts": {str(s): round(100.0 * int(rating_counts.get(s, 0)) / len(df), 2) for s in range(1, 6)},
    }

    # Graph density checks
    g_full = analyze_bipartite_graph(df, "Full Silver")

    prods_ge2 = prod_counts[prod_counts >= 2].index
    df_prod2 = df[df["product_id"].isin(prods_ge2)]
    g_prod2 = analyze_bipartite_graph(df_prod2, "Products >= 2 reviews")

    u_counts_p2 = df_prod2.groupby("user_id").size()
    df_core2 = df_prod2[df_prod2["user_id"].isin(u_counts_p2[u_counts_p2 >= 2].index)]
    g_core2 = analyze_bipartite_graph(df_core2, "Products >= 2 & Users >= 2")

    metrics = {
        "summary": summary,
        "graph_full": g_full,
        "graph_prod_ge_2": g_prod2,
        "graph_prod2_user2": g_core2,
    }
    (args.out_dir / "eda_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_eda_markdown(metrics, args.out_dir / "eda_report.md")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
