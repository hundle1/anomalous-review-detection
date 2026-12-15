"""
Tiki Public API Crawler for Member 1 (Bronze Layer - Raw Collection).

Endpoints:
  - Listings: https://tiki.vn/api/personalish/v1/blocks/listings
  - Reviews : https://tiki.vn/api/v2/reviews

Features:
  - Deep crawl into high user-overlap categories (default: 8322 Nhà Sách Tiki, 1520 Làm Đẹp - Sức Khỏe)
  - Filter products with review_count >= 50
  - Random rate limiting (0.5 - 1.5s) + retry with backoff on network errors / HTTP 429 / 5xx
  - SQLite checkpointing (data/bronze/tiki/checkpoint.sqlite) for resumable crawling & deduplication
  - Partitioned output:
      data/bronze/tiki/dt=<YYYY-MM-DD>/products_cat_<cat>.jsonl
      data/bronze/tiki/dt=<YYYY-MM-DD>/reviews_cat_<cat>.jsonl
      data/bronze/tiki/dt=<YYYY-MM-DD>/reviews.jsonl
      data/bronze/tiki/dt=<YYYY-MM-DD>/reviews.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import random
import shutil
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

LISTINGS_URL = "https://tiki.vn/api/personalish/v1/blocks/listings"
REVIEWS_URL = "https://tiki.vn/api/v2/reviews"

DEFAULT_CATEGORIES = [8322, 1520]  # 8322: Nhà Sách Tiki, 1520: Làm Đẹp - Sức Khỏe
VN_TZ = timezone(timedelta(hours=7))

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://tiki.vn/",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("tiki_crawler")


class AntiBotBlockedError(RuntimeError):
    """Raised when the remote WAF/anti-bot gate blocks API access (HTTP 403)."""


class CheckpointDB:
    """SQLite checkpoint store to resume product/review pagination and deduplicate reviews."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS category_progress (
                category_id INTEGER PRIMARY KEY,
                last_listing_page INTEGER NOT NULL DEFAULT 0,
                completed INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS products (
                product_id INTEGER PRIMARY KEY,
                category_id INTEGER NOT NULL,
                spid INTEGER,
                seller_id INTEGER,
                name TEXT,
                review_count INTEGER NOT NULL DEFAULT 0,
                rating_average REAL,
                last_review_page INTEGER NOT NULL DEFAULT 0,
                completed INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS seen_reviews (
                review_id INTEGER PRIMARY KEY,
                category_id INTEGER NOT NULL
            );
            """
        )
        self.conn.commit()

    def get_category_page(self, category_id: int) -> tuple[int, bool]:
        row = self.conn.execute(
            "SELECT last_listing_page, completed FROM category_progress WHERE category_id = ?",
            (category_id,),
        ).fetchone()
        if row is None:
            return 0, False
        return int(row[0]), bool(row[1])

    def update_category_page(self, category_id: int, page: int, completed: bool = False) -> None:
        self.conn.execute(
            """
            INSERT INTO category_progress (category_id, last_listing_page, completed)
            VALUES (?, ?, ?)
            ON CONFLICT(category_id) DO UPDATE SET
                last_listing_page = excluded.last_listing_page,
                completed = excluded.completed
            """,
            (category_id, page, int(completed)),
        )
        self.conn.commit()

    def upsert_product(self, product: dict[str, Any], category_id: int) -> bool:
        """Insert product if new. Returns True if newly inserted."""
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO products
                (product_id, category_id, spid, seller_id, name, review_count, rating_average)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(product["id"]),
                category_id,
                product.get("spid") or product.get("seller_product_id"),
                product.get("seller_id"),
                product.get("name", ""),
                int(product.get("review_count") or 0),
                product.get("rating_average"),
            ),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def get_pending_products(self, category_id: int) -> list[tuple[int, int | None, int | None, int]]:
        rows = self.conn.execute(
            """
            SELECT product_id, spid, seller_id, last_review_page
            FROM products
            WHERE category_id = ? AND completed = 0
            ORDER BY review_count DESC, product_id ASC
            """,
            (category_id,),
        ).fetchall()
        return [(int(r[0]), r[1], r[2], int(r[3])) for r in rows]

    def update_product_page(self, product_id: int, page: int, completed: bool = False) -> None:
        self.conn.execute(
            "UPDATE products SET last_review_page = ?, completed = ? WHERE product_id = ?",
            (page, int(completed), product_id),
        )
        self.conn.commit()

    def register_review_id(self, review_id: int, category_id: int) -> bool:
        """Returns True if review_id was not seen before."""
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO seen_reviews (review_id, category_id) VALUES (?, ?)",
            (review_id, category_id),
        )
        return cur.rowcount > 0

    def total_reviews(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM seen_reviews").fetchone()
        return int(row[0]) if row else 0

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def request_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    sleep_min: float,
    sleep_max: float,
    max_retries: int = 4,
    timeout: int = 20,
) -> dict[str, Any]:
    """Perform GET request with rate limiting, backoff retry on 429/5xx, and 403 detection."""
    for attempt in range(1, max_retries + 1):
        time.sleep(random.uniform(sleep_min, sleep_max))
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            wait = min(30.0, (2 ** attempt) + random.uniform(0.5, 1.5))
            logger.warning("Network error (%s). Retry %d/%d in %.1fs...", exc, attempt, max_retries, wait)
            if attempt == max_retries:
                raise
            time.sleep(wait)
            continue

        if resp.status_code == 200:
            try:
                return resp.json()
            except ValueError as exc:
                raise RuntimeError(f"Expected JSON from {url}, got non-JSON body.") from exc

        if resp.status_code == 403:
            server = resp.headers.get("Server", "unknown")
            ctype = resp.headers.get("Content-Type", "")
            raise AntiBotBlockedError(
                f"HTTP 403 Forbidden from {url} (Server={server}, Content-Type={ctype}). "
                "Tiki API is currently gated by an anti-bot WAF challenge."
            )

        if resp.status_code in (429, 500, 502, 503, 504):
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else min(60.0, (2 ** attempt) + random.uniform(1.0, 2.5))
            logger.warning(
                "HTTP %d on %s (attempt %d/%d). Backing off %.1fs...",
                resp.status_code,
                url,
                attempt,
                max_retries,
                wait,
            )
            if attempt == max_retries:
                resp.raise_for_status()
            time.sleep(wait)
            continue

        resp.raise_for_status()

    raise RuntimeError(f"Exhausted retries for {url}")


def normalize_review(raw: dict[str, Any], product_id: int, category_id: int, fallback_seller_id: int | None) -> dict[str, Any] | None:
    """Normalize a raw Tiki review object into the Bronze JSONL schema."""
    review_id = raw.get("id")
    customer_id = raw.get("customer_id")
    if customer_id is None and isinstance(raw.get("created_by"), dict):
        customer_id = raw["created_by"].get("id")

    if review_id is None or customer_id is None:
        return None

    seller_id = None
    if isinstance(raw.get("seller"), dict):
        seller_id = raw["seller"].get("id")
    if seller_id is None:
        seller_id = raw.get("seller_id", fallback_seller_id)

    content = raw.get("content")
    if content is None:
        content = ""
    else:
        content = str(content).strip()

    return {
        "review_id": int(review_id),
        "user_id": f"u_{customer_id}",
        "product_id": f"p_{product_id}",
        "review_content": content,
        "star_rating": int(raw["rating"]) if raw.get("rating") is not None else None,
        "review_timestamp": int(raw["created_at"]) if raw.get("created_at") is not None else None,
        "category_id": int(category_id),
        "seller_id": int(seller_id) if seller_id is not None else None,
        "crawled_at": datetime.now(VN_TZ).isoformat(timespec="seconds"),
    }


def crawl_category_products(
    session: requests.Session,
    db: CheckpointDB,
    category_id: int,
    min_reviews: int,
    max_listing_pages: int,
    products_out_path: Path,
    sleep_min: float,
    sleep_max: float,
) -> None:
    last_page, completed = db.get_category_page(category_id)
    if completed:
        logger.info("[Cat %d] Listings already completed in checkpoint.", category_id)
        return

    products_out_path.parent.mkdir(parents=True, exist_ok=True)
    with products_out_path.open("a", encoding="utf-8") as fout:
        for page in range(last_page + 1, max_listing_pages + 1):
            params = {
                "limit": 40,
                "include": "advertisement",
                "aggregations": 2,
                "sort": "top_seller",
                "page": page,
                "category": category_id,
            }
            payload = request_json(session, LISTINGS_URL, params, sleep_min, sleep_max)
            items = payload.get("data", [])
            if not items:
                db.update_category_page(category_id, page, completed=True)
                logger.info("[Cat %d] Reached empty listing page %d. Done.", category_id, page)
                break

            kept = 0
            for item in items:
                rev_cnt = int(item.get("review_count") or 0)
                if rev_cnt < min_reviews:
                    continue
                if db.upsert_product(item, category_id):
                    kept += 1
                    record = {
                        "product_id": f"p_{item['id']}",
                        "raw_product_id": int(item["id"]),
                        "category_id": category_id,
                        "spid": item.get("spid") or item.get("seller_product_id"),
                        "seller_id": item.get("seller_id"),
                        "name": item.get("name"),
                        "review_count": rev_cnt,
                        "rating_average": item.get("rating_average"),
                        "price": item.get("price"),
                        "crawled_at": datetime.now(VN_TZ).isoformat(timespec="seconds"),
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            paging = payload.get("paging", {})
            last_total_page = int(paging.get("last_page") or max_listing_pages)
            is_done = page >= min(last_total_page, max_listing_pages)
            db.update_category_page(category_id, page, completed=is_done)
            logger.info("[Cat %d] Listing page %d/%d -> kept %d new products (review_count >= %d)", category_id, page, last_total_page, kept, min_reviews)
            if is_done:
                break


def crawl_category_reviews(
    session: requests.Session,
    db: CheckpointDB,
    category_id: int,
    target_reviews: int,
    max_pages_per_product: int,
    cat_reviews_path: Path,
    combined_reviews_path: Path,
    sleep_min: float,
    sleep_max: float,
) -> None:
    pending = db.get_pending_products(category_id)
    logger.info("[Cat %d] Pending products to crawl reviews: %d", category_id, len(pending))

    cat_reviews_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        cat_reviews_path.open("a", encoding="utf-8") as f_cat,
        combined_reviews_path.open("a", encoding="utf-8") as f_all,
    ):
        for product_id, spid, seller_id, last_page in pending:
            if db.total_reviews() >= target_reviews:
                logger.info("Reached target_reviews=%d. Stopping.", target_reviews)
                return

            for page in range(last_page + 1, max_pages_per_product + 1):
                params: dict[str, Any] = {
                    "limit": 20,
                    "include": "comments",
                    "page": page,
                    "product_id": product_id,
                }
                if spid is not None:
                    params["spid"] = spid
                if seller_id is not None:
                    params["seller_id"] = seller_id

                payload = request_json(session, REVIEWS_URL, params, sleep_min, sleep_max)
                items = payload.get("data", [])
                if not items:
                    db.update_product_page(product_id, page, completed=True)
                    break

                added = 0
                for raw in items:
                    norm = normalize_review(raw, product_id, category_id, seller_id)
                    if norm is None:
                        continue
                    if db.register_review_id(norm["review_id"], category_id):
                        line = json.dumps(norm, ensure_ascii=False) + "\n"
                        f_cat.write(line)
                        f_all.write(line)
                        added += 1

                db.commit()
                paging = payload.get("paging", {})
                last_total_page = int(paging.get("last_page") or page)
                is_done = page >= min(last_total_page, max_pages_per_product)
                db.update_product_page(product_id, page, completed=is_done)

                total_now = db.total_reviews()
                logger.info(
                    "[Cat %d | Product %d] Page %d/%d -> +%d new reviews (total=%d/%d)",
                    category_id,
                    product_id,
                    page,
                    last_total_page,
                    added,
                    total_now,
                    target_reviews,
                )
                if total_now >= target_reviews or is_done:
                    break


def compress_gzip(src_path: Path, dst_path: Path) -> None:
    if not src_path.exists():
        return
    with src_path.open("rb") as f_in, gzip.open(dst_path, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)
    logger.info("Compressed %s -> %s (%.2f MB)", src_path.name, dst_path.name, dst_path.stat().st_size / (1024 * 1024))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crawl Vietnamese reviews from Tiki Public API to Bronze JSONL.")
    parser.add_argument("--categories", type=int, nargs="+", default=DEFAULT_CATEGORIES, help="Tiki category IDs (default: 8322 1520)")
    parser.add_argument("--min-reviews", type=int, default=50, help="Minimum review_count per product (default: 50)")
    parser.add_argument("--target-reviews", type=int, default=5000, help="Target total reviews to collect (default: 5000; set 100000 for full run)")
    parser.add_argument("--max-listing-pages", type=int, default=30, help="Max listing pages per category")
    parser.add_argument("--max-review-pages", type=int, default=100, help="Max review pages per product (20 reviews/page)")
    parser.add_argument("--sleep-min", type=float, default=0.5, help="Min sleep seconds between requests")
    parser.add_argument("--sleep-max", type=float, default=1.5, help="Max sleep seconds between requests")
    parser.add_argument("--date", type=str, default=datetime.now(VN_TZ).strftime("%Y-%m-%d"), help="Partition date YYYY-MM-DD")
    parser.add_argument("--base-dir", type=Path, default=Path("data/bronze/tiki"), help="Base bronze directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    partition_dir = args.base_dir / f"dt={args.date}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.base_dir / "checkpoint.sqlite"
    combined_reviews_path = partition_dir / "reviews.jsonl"
    combined_gz_path = partition_dir / "reviews.jsonl.gz"

    db = CheckpointDB(checkpoint_path)
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)

    try:
        logger.info("Starting Tiki crawl | categories=%s | target_reviews=%d | partition=%s", args.categories, args.target_reviews, partition_dir)
        for cat_id in args.categories:
            if db.total_reviews() >= args.target_reviews:
                break
            products_path = partition_dir / f"products_cat_{cat_id}.jsonl"
            cat_reviews_path = partition_dir / f"reviews_cat_{cat_id}.jsonl"
            crawl_category_products(
                session=session,
                db=db,
                category_id=cat_id,
                min_reviews=args.min_reviews,
                max_listing_pages=args.max_listing_pages,
                products_out_path=products_path,
                sleep_min=args.sleep_min,
                sleep_max=args.sleep_max,
            )
            crawl_category_reviews(
                session=session,
                db=db,
                category_id=cat_id,
                target_reviews=args.target_reviews,
                max_pages_per_product=args.max_review_pages,
                cat_reviews_path=cat_reviews_path,
                combined_reviews_path=combined_reviews_path,
                sleep_min=args.sleep_min,
                sleep_max=args.sleep_max,
            )

        if combined_reviews_path.exists() and combined_reviews_path.stat().st_size > 0:
            compress_gzip(combined_reviews_path, combined_gz_path)
        logger.info("Crawl finished. Total unique reviews in checkpoint: %d", db.total_reviews())
    except AntiBotBlockedError as exc:
        logger.error("BLOCKED BY WAF/ANTI-BOT: %s", exc)
        raise SystemExit(2) from exc
    finally:
        session.close()
        db.close()


if __name__ == "__main__":
    main()
