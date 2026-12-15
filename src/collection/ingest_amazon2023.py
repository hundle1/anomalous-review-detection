"""
Streaming Ingestion for Amazon Reviews 2023 (McAuley Lab / HuggingFace) -> Bronze Layer.

Features:
  - Streams raw JSONL directly over HTTP from HuggingFace (no full-file disk download, low RAM).
  - 2-pass streaming selection:
      Pass 1: Identifies all user_ids with >= 2 distinct products (non-empty review_content).
      Pass 2: Streams and writes selected users' complete review histories (plus optional top-up
              if needed to reach target_reviews) directly into gzip-compressed Bronze JSONL.
  - Normalizes to the exact 9-field Bronze schema:
      review_id, user_id, product_id, review_content, star_rating,
      review_timestamp, category_id, seller_id, crawled_at
  - Output path: data/bronze/amazon/dt=<YYYY-MM-DD>/reviews.jsonl.gz

Usage:
  uv run python src/collection/ingest_amazon2023.py --target-reviews 95000 --date 2026-12-13
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import requests

HF_BASE_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
    "/resolve/main/raw/review_categories/{category}.jsonl"
)

CATEGORY_ID_MAP = {
    "All_Beauty": 1001,
    "Health_and_Personal_Care": 1002,
}

VN_TZ = timezone(timedelta(hours=7))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("amazon2023_ingest")


def make_review_id(user_id: str, product_id: str, timestamp_sec: int, category_id: int) -> int:
    """Deterministic positive 63-bit integer review_id (PostgreSQL BIGINT compatible)."""
    key = f"{user_id}|{product_id}|{timestamp_sec}|{category_id}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def stream_category(category: str, timeout: int = 30) -> Iterator[dict]:
    """Stream JSON objects line-by-line from HuggingFace raw category JSONL."""
    url = HF_BASE_URL.format(category=category)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(chunk_size=1024 * 64):
            if not raw_line:
                continue
            try:
                yield json.loads(raw_line)
            except json.JSONDecodeError:
                continue


def extract_valid_fields(raw: dict, category_id: int) -> tuple[str, str, str, int, int] | None:
    """Validate and extract (user_id, product_id, review_content, star_rating, ts_sec)."""
    uid = raw.get("user_id")
    pid = raw.get("parent_asin") or raw.get("asin")
    text = raw.get("text")
    rating = raw.get("rating")
    ts = raw.get("timestamp")

    if not uid or not pid or text is None or rating is None or ts is None:
        return None

    content = str(text).strip()
    if not content:
        return None

    try:
        star = int(round(float(rating)))
        if not (1 <= star <= 5):
            return None
        ts_val = int(ts)
        # Amazon Reviews 2023 timestamps are in milliseconds -> convert to Unix seconds
        ts_sec = ts_val // 1000 if ts_val > 10_000_000_000 else ts_val
    except (TypeError, ValueError):
        return None

    return str(uid), str(pid), content, star, ts_sec


def pass1_find_repeat_users(categories: list[str], min_target: int) -> tuple[list[str], dict[str, int]]:
    """
    Stream categories to identify all user_ids with >= 2 distinct products.
    Uses compact memory (no per-user product set allocation).
    Returns (used_categories, repeat_user_review_counts).
    """
    user_first_prod: dict[str, str] = {}
    user_first_count: dict[str, int] = {}
    repeat_user_counts: dict[str, int] = {}
    used_categories: list[str] = []

    for cat in categories:
        cat_id = CATEGORY_ID_MAP.get(cat, 1999)
        used_categories.append(cat)
        scanned = 0
        valid = 0
        logger.info("[Pass 1] Streaming %s (category_id=%d)...", cat, cat_id)

        for raw in stream_category(cat):
            scanned += 1
            parsed = extract_valid_fields(raw, cat_id)
            if parsed is None:
                continue
            valid += 1
            uid, pid, _, _, _ = parsed

            if uid in repeat_user_counts:
                repeat_user_counts[uid] += 1
            elif uid not in user_first_prod:
                user_first_prod[uid] = pid
                user_first_count[uid] = 1
            elif user_first_prod[uid] == pid:
                user_first_count[uid] += 1
            else:
                # Found a 2nd distinct product for this user!
                repeat_user_counts[uid] = user_first_count.pop(uid) + 1
                del user_first_prod[uid]

            if scanned % 200_000 == 0:
                logger.info(
                    "  [Pass 1 | %s] scanned=%d, valid=%d, repeat_users=%d (reviews=%d)",
                    cat,
                    scanned,
                    valid,
                    len(repeat_user_counts),
                    sum(repeat_user_counts.values()),
                )

        total_repeat_reviews = sum(repeat_user_counts.values())
        logger.info(
            "[Pass 1] Finished %s: scanned=%d, valid=%d | cumulative repeat_users=%d (reviews=%d)",
            cat,
            scanned,
            valid,
            len(repeat_user_counts),
            total_repeat_reviews,
        )
        if total_repeat_reviews >= min_target:
            logger.info("[Pass 1] Enough repeat-user reviews (%d >= %d). Stopping Pass 1.", total_repeat_reviews, min_target)
            break

    return used_categories, repeat_user_counts


def select_target_users(repeat_user_counts: dict[str, int], target_reviews: int) -> set[str]:
    """
    Select complete user histories from repeat_users up to target_reviews.
    Sorting by review count descending prioritizes the densest users for Louvain graph mining.
    """
    sorted_users = sorted(repeat_user_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    selected: set[str] = set()
    acc = 0
    for uid, cnt in sorted_users:
        if acc >= target_reviews:
            break
        selected.add(uid)
        acc += cnt
    logger.info(
        "Selected %d repeat users (~%d expected reviews, target=%d).",
        len(selected),
        acc,
        target_reviews,
    )
    return selected


def pass2_write_bronze(
    categories: list[str],
    selected_users: set[str],
    target_reviews: int,
    out_gz_path: Path,
) -> int:
    """Stream categories again and write normalized 9-field Bronze records to reviews.jsonl.gz."""
    out_gz_path.parent.mkdir(parents=True, exist_ok=True)
    crawled_at = datetime.now(VN_TZ).isoformat(timespec="seconds")

    seen_review_ids: set[int] = set()
    written_repeat = 0
    written_topup = 0
    need_topup = len(selected_users) == 0

    # First calculate if repeat users alone cover target_reviews
    with gzip.open(out_gz_path, "wt", encoding="utf-8", compresslevel=6) as fout:
        for cat in categories:
            cat_id = CATEGORY_ID_MAP.get(cat, 1999)
            logger.info("[Pass 2] Writing selected reviews from %s (category_id=%d)...", cat, cat_id)
            for raw in stream_category(cat):
                parsed = extract_valid_fields(raw, cat_id)
                if parsed is None:
                    continue
                uid, pid, content, star, ts_sec = parsed

                if uid not in selected_users:
                    continue

                rid = make_review_id(uid, pid, ts_sec, cat_id)
                if rid in seen_review_ids:
                    continue
                seen_review_ids.add(rid)

                record = {
                    "review_id": rid,
                    "user_id": uid,
                    "product_id": pid,
                    "review_content": content,
                    "star_rating": star,
                    "review_timestamp": ts_sec,
                    "category_id": cat_id,
                    "seller_id": None,
                    "crawled_at": crawled_at,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                written_repeat += 1

        # If repeat users alone were slightly under target_reviews, top up with non-empty reviews
        if written_repeat < target_reviews and (written_repeat < 80_000 or need_topup):
            remaining = target_reviews - written_repeat
            logger.info("[Pass 2] Topping up %d additional non-empty reviews...", remaining)
            for cat in categories:
                if written_topup >= remaining:
                    break
                cat_id = CATEGORY_ID_MAP.get(cat, 1999)
                for raw in stream_category(cat):
                    if written_topup >= remaining:
                        break
                    parsed = extract_valid_fields(raw, cat_id)
                    if parsed is None:
                        continue
                    uid, pid, content, star, ts_sec = parsed
                    if uid in selected_users:
                        continue
                    rid = make_review_id(uid, pid, ts_sec, cat_id)
                    if rid in seen_review_ids:
                        continue
                    seen_review_ids.add(rid)
                    record = {
                        "review_id": rid,
                        "user_id": uid,
                        "product_id": pid,
                        "review_content": content,
                        "star_rating": star,
                        "review_timestamp": ts_sec,
                        "category_id": cat_id,
                        "seller_id": None,
                        "crawled_at": crawled_at,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written_topup += 1

    total = written_repeat + written_topup
    size_mb = out_gz_path.stat().st_size / (1024 * 1024)
    logger.info(
        "[Pass 2] Done! Wrote %d reviews (repeat_users=%d, topup=%d) -> %s (%.2f MB)",
        total,
        written_repeat,
        written_topup,
        out_gz_path,
        size_mb,
    )
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream Amazon Reviews 2023 into Bronze JSONL.GZ.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["All_Beauty", "Health_and_Personal_Care"],
        help="Categories to stream in priority order (default: All_Beauty Health_and_Personal_Care)",
    )
    parser.add_argument(
        "--target-reviews",
        type=int,
        default=95000,
        help="Target review count (80000-100000 recommended; default: 95000)",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=datetime.now(VN_TZ).strftime("%Y-%m-%d"),
        help="Partition date YYYY-MM-DD",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("data/bronze/amazon"),
        help="Base Bronze directory for Amazon data",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_gz_path = args.base_dir / f"dt={args.date}" / "reviews.jsonl.gz"

    used_cats, repeat_user_counts = pass1_find_repeat_users(args.categories, min_target=args.target_reviews)
    selected_users = select_target_users(repeat_user_counts, target_reviews=args.target_reviews)
    pass2_write_bronze(used_cats, selected_users, args.target_reviews, out_gz_path)


if __name__ == "__main__":
    main()
