"""
Bronze -> Silver ETL Pipeline, PostgreSQL Loader, MinIO Uploader & NLP Dataset Splitter.

Steps:
  1. Load Bronze reviews from local .jsonl.gz (or MinIO `bronze` bucket with --from-minio).
  2. Clean English text for Sentiment & Inconsistency Detection:
       - Decode HTML entities, remove HTML tags and URLs, normalize whitespace.
       - Create `clean_content` (lowercase, keep basic punctuation & negation words — NO negation stopword removal).
       - Deduplicate on (user_id, product_id, review_content) and filter out reviews with < 3 words.
       - Add metadata columns: char_len, word_count, review_datetime (UTC).
  3. Export `data/silver/amazon/reviews_silver.parquet` and upload to MinIO bucket `silver`.
  4. Initialize `silver_reviews` table in PostgreSQL (via `init_db.sql`) and bulk-load all rows.
  5. Stratified split by `star_rating`: train (70%), val (15%), test (15%) with random_state=42.
  6. Extract `annotation_sample_500.csv` (100 per star 1-5, prioritizing VADER sentiment-rating inconsistencies).

Usage:
  uv run python src/processing/etl_bronze_to_silver.py
"""

from __future__ import annotations

import argparse
import gzip
import html
import io
import json
import logging
import os
import re
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import psycopg
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("silver_etl")

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
# Keep letters, digits, whitespace, and basic sentiment/contraction punctuation (.,!?'-)
CLEAN_NON_BASIC_RE = re.compile(r"[^a-z0-9\s\.,!\?'\-]")


def clean_display_text(text: str) -> str:
    """Decode HTML entities, strip HTML tags & URLs, normalize whitespace (preserve case)."""
    s = html.unescape(html.unescape(str(text)))
    s = HTML_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def make_clean_content(display_text: str) -> str:
    """Lowercase and retain basic punctuation & negation words (not, don't, never, but...)."""
    s = display_text.lower()
    s = CLEAN_NON_BASIC_RE.sub(" ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def load_bronze_dataframe(local_path: Path, from_minio: bool = False, minio_key: str | None = None) -> pd.DataFrame:
    if from_minio:
        s3 = get_s3_client()
        bucket = os.getenv("MINIO_BRONZE_BUCKET", "bronze")
        key = minio_key or "amazon/dt=2026-12-13/reviews.jsonl.gz"
        logger.info("Downloading Bronze data from s3://%s/%s ...", bucket, key)
        buf = io.BytesIO()
        s3.download_fileobj(bucket, key, buf)
        buf.seek(0)
        with gzip.open(buf, "rt", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
    else:
        logger.info("Reading Bronze data from %s ...", local_path)
        opener = gzip.open if local_path.suffix == ".gz" else open
        with opener(local_path, "rt", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

    df = pd.DataFrame(records)
    logger.info("Loaded %d raw Bronze records.", len(df))
    return df


def transform_bronze_to_silver(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats: dict[str, int] = {"raw_rows": len(df)}

    # Ensure required columns are non-null
    df = df.dropna(subset=["review_id", "user_id", "product_id", "review_content", "star_rating", "review_timestamp"]).copy()
    stats["after_dropna"] = len(df)

    # Clean text
    df["review_content"] = df["review_content"].map(clean_display_text)
    df["clean_content"] = df["review_content"].map(make_clean_content)

    # Compute length metadata
    df["char_len"] = df["review_content"].str.len().astype("int32")
    df["word_count"] = df["clean_content"].str.split().str.len().astype("int32")

    # Deduplicate on (user_id, product_id, review_content)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["user_id", "product_id", "review_content"], keep="first")
    df = df.drop_duplicates(subset=["review_id"], keep="first")
    stats["removed_duplicates"] = before_dedup - len(df)

    # Filter out reviews with < 3 words
    before_short = len(df)
    df = df[df["word_count"] >= 3].copy()
    stats["removed_short_lt3_words"] = before_short - len(df)

    # Normalize dtypes & UTC datetime
    df["review_id"] = df["review_id"].astype("int64")
    df["user_id"] = df["user_id"].astype("string")
    df["product_id"] = df["product_id"].astype("string")
    df["star_rating"] = df["star_rating"].astype("int16")
    df["review_timestamp"] = df["review_timestamp"].astype("int64")
    df["review_datetime"] = pd.to_datetime(df["review_timestamp"], unit="s", utc=True)
    df["category_id"] = pd.to_numeric(df["category_id"], errors="coerce").astype("Int64")
    df["seller_id"] = pd.to_numeric(df["seller_id"], errors="coerce").astype("Int64")
    df["crawled_at"] = pd.to_datetime(df["crawled_at"], utc=True, errors="coerce")

    cols = [
        "review_id",
        "user_id",
        "product_id",
        "review_content",
        "clean_content",
        "star_rating",
        "review_timestamp",
        "review_datetime",
        "char_len",
        "word_count",
        "category_id",
        "seller_id",
        "crawled_at",
    ]
    df = df[cols].reset_index(drop=True)
    stats["silver_rows"] = len(df)
    logger.info(
        "Silver transform complete: %d raw -> %d clean (dedup=-%d, <3 words=-%d)",
        stats["raw_rows"],
        stats["silver_rows"],
        stats["removed_duplicates"],
        stats["removed_short_lt3_words"],
    )
    return df, stats


def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("MINIO_ENDPOINT", "http://localhost:9000"),
        aws_access_key_id=os.getenv("MINIO_ROOT_USER", "minioadmin"),
        aws_secret_access_key=os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123"),
        region_name="us-east-1",
    )


def upload_to_minio(local_path: Path, bucket: str, key: str) -> None:
    s3 = get_s3_client()
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)
    s3.upload_file(str(local_path), bucket, key)
    size_mb = local_path.stat().st_size / (1024 * 1024)
    logger.info("Uploaded %s -> s3://%s/%s (%.2f MB)", local_path, bucket, key, size_mb)


def load_to_postgres(df: pd.DataFrame, init_sql_path: Path) -> int:
    dsn = (
        f"host={os.getenv('POSTGRES_HOST', 'localhost')} "
        f"port={os.getenv('POSTGRES_PORT', '5432')} "
        f"dbname={os.getenv('POSTGRES_DB', 'ecommerce_reviews')} "
        f"user={os.getenv('POSTGRES_USER', 'wm_user')} "
        f"password={os.getenv('POSTGRES_PASSWORD', 'wm_pass123')}"
    )
    sql_ddl = init_sql_path.read_text(encoding="utf-8")

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_ddl)
            cur.execute("TRUNCATE TABLE silver_reviews;")

            cols = list(df.columns)
            col_list = ", ".join(cols)
            copy_sql = f"COPY silver_reviews ({col_list}) FROM STDIN"

            logger.info("Bulk-loading %d rows into PostgreSQL `silver_reviews` via COPY...", len(df))
            with cur.copy(copy_sql) as copy:
                for row in df.itertuples(index=False, name=None):
                    cleaned_row = tuple(None if pd.isna(v) else v for v in row)
                    copy.write_row(cleaned_row)

            cur.execute("SELECT COUNT(*) FROM silver_reviews;")
            pg_count = int(cur.fetchone()[0])
        conn.commit()

    logger.info("PostgreSQL `silver_reviews` now holds %d rows.", pg_count)
    return pg_count


def create_stratified_splits(df: pd.DataFrame, splits_dir: Path, seed: int = 42) -> dict[str, int]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["star_rating"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["star_rating"],
        random_state=seed,
    )

    train_df.reset_index(drop=True).to_parquet(splits_dir / "train.parquet", index=False)
    val_df.reset_index(drop=True).to_parquet(splits_dir / "val.parquet", index=False)
    test_df.reset_index(drop=True).to_parquet(splits_dir / "test.parquet", index=False)

    sizes = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}
    logger.info("Stratified splits saved to %s: %s", splits_dir, sizes)
    return sizes


def create_annotation_sample_500(df: pd.DataFrame, out_csv: Path, seed: int = 42) -> dict[str, int]:
    """
    Create 500-row balanced sample (100 per star 1-5) prioritizing suspected
    sentiment-rating inconsistencies detected via VADER compound score.
    """
    logger.info("Scoring candidate pool with VADER to prioritize suspected inconsistencies...")
    analyzer = SentimentIntensityAnalyzer()
    rng = np.random.default_rng(seed)

    # Sample up to 6,000 candidates per star rating for fast VADER scoring
    selected_frames = []
    suspect_counts: dict[str, int] = {}

    for star in range(1, 6):
        star_df = df[df["star_rating"] == star]
        pool_n = min(len(star_df), 6000)
        pool = star_df.sample(n=pool_n, random_state=seed + star).copy()
        pool["vader_compound"] = pool["review_content"].map(lambda t: analyzer.polarity_scores(t)["compound"])

        if star in (4, 5):
            # High star rating but negative text -> suspected inconsistency
            suspects = pool[pool["vader_compound"] <= -0.15].sort_values("vader_compound", ascending=True)
        elif star in (1, 2):
            # Low star rating but positive text -> suspected inconsistency
            suspects = pool[pool["vader_compound"] >= 0.35].sort_values("vader_compound", ascending=False)
        else:
            # 3-star neutral rating but strongly polarized text
            suspects = pool[pool["vader_compound"].abs() >= 0.60].assign(
                abs_v=lambda d: d["vader_compound"].abs()
            ).sort_values("abs_v", ascending=False).drop(columns=["abs_v"])

        # Take up to 50 suspected inconsistent + fill remaining up to 100 with normal random reviews
        n_suspect = min(50, len(suspects))
        chosen_suspects = suspects.head(n_suspect)
        remaining_pool = pool.drop(index=chosen_suspects.index)
        n_normal = 100 - n_suspect
        chosen_normal = remaining_pool.sample(n=n_normal, random_state=int(rng.integers(0, 100_000)))

        combined = pd.concat([chosen_suspects, chosen_normal], ignore_index=True)
        selected_frames.append(combined)
        suspect_counts[f"star_{star}_suspects"] = n_suspect

    sample_df = pd.concat(selected_frames, ignore_index=True)
    # Shuffle deterministically so annotators don't see star-ordered blocks
    sample_df = sample_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    out_df = pd.DataFrame(
        {
            "review_id": sample_df["review_id"],
            "star_rating": sample_df["star_rating"],
            "review_content": sample_df["review_content"],
            "manual_sentiment": "",
            "is_inconsistent": "",
        }
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info("Saved 500-row annotation sample to %s | VADER suspects per star: %s", out_csv, suspect_counts)
    return suspect_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bronze -> Silver ETL Pipeline for Amazon Reviews 2023.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/bronze/amazon/dt=2026-12-13/reviews.jsonl.gz"),
        help="Path to local Bronze JSONL.GZ file",
    )
    parser.add_argument("--from-minio", action="store_true", help="Read Bronze file directly from MinIO instead of local disk")
    parser.add_argument("--silver-dir", type=Path, default=Path("data/silver/amazon"), help="Output Silver directory")
    parser.add_argument("--init-sql", type=Path, default=Path("src/processing/init_db.sql"), help="PostgreSQL DDL file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits and sampling")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    args.silver_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = args.silver_dir / "splits"

    # 1. Load & Clean
    raw_df = load_bronze_dataframe(args.input, from_minio=args.from_minio)
    silver_df, etl_stats = transform_bronze_to_silver(raw_df)

    # 2. Save Silver Parquet & Upload to MinIO `silver`
    silver_parquet = args.silver_dir / "reviews_silver.parquet"
    silver_df.to_parquet(silver_parquet, index=False)
    logger.info("Saved Silver Parquet: %s (%.2f MB)", silver_parquet, silver_parquet.stat().st_size / (1024 * 1024))
    upload_to_minio(silver_parquet, "silver", "amazon/reviews_silver.parquet")

    # 3. Load to PostgreSQL
    pg_count = load_to_postgres(silver_df, args.init_sql)

    # 4. Stratified Splits + Upload to MinIO `silver`
    split_sizes = create_stratified_splits(silver_df, splits_dir, seed=args.seed)
    for name in ("train.parquet", "val.parquet", "test.parquet"):
        upload_to_minio(splits_dir / name, "silver", f"amazon/splits/{name}")

    # 5. Annotation Sample 500
    ann_csv = splits_dir / "annotation_sample_500.csv"
    suspect_counts = create_annotation_sample_500(silver_df, ann_csv, seed=args.seed)
    upload_to_minio(ann_csv, "silver", "amazon/splits/annotation_sample_500.csv")

    summary = {
        "etl_stats": etl_stats,
        "postgres_rows": pg_count,
        "split_sizes": split_sizes,
        "annotation_sample_suspects": suspect_counts,
        "silver_parquet_mb": round(silver_parquet.stat().st_size / (1024 * 1024), 2),
    }
    summary_path = args.silver_dir / "etl_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("ETL Summary saved to %s", summary_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
