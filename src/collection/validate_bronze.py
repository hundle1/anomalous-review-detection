"""
Validate Bronze layer JSONL / JSONL.GZ review files for data quality & Graph Mining readiness.

Metrics checked:
  - Total rows & duplicate review_id count
  - Unique user_id, unique product_id
  - Missing required fields & empty review_content rate
  - Star rating distribution (1 to 5)
  - Graph density: users who reviewed >= 2, >= 3, >= 5 distinct products

Usage:
  uv run python src/collection/validate_bronze.py data/bronze/tiki/dt=2026-12-13/reviews.jsonl
  uv run python src/collection/validate_bronze.py data/bronze/tiki/dt=2026-12-13/reviews.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

REQUIRED_FIELDS = ("user_id", "product_id", "review_content", "star_rating", "review_timestamp")


def iter_jsonl(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[WARN] Invalid JSON at {path.name}:{line_no}: {exc}")


def resolve_input_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        combined = target / "reviews.jsonl"
        if combined.exists():
            return [combined]
        combined_gz = target / "reviews.jsonl.gz"
        if combined_gz.exists():
            return [combined_gz]
        return sorted(target.glob("reviews*.jsonl*"))
    raise FileNotFoundError(f"Input path not found: {target}")


def validate(paths: list[Path]) -> dict:
    total_rows = 0
    seen_review_ids: set = set()
    duplicate_review_ids = 0

    missing_field_counts: Counter[str] = Counter()
    empty_content_count = 0
    rating_dist: Counter[int] = Counter()
    invalid_rating_count = 0

    user_products: dict[str, set[str]] = defaultdict(set)
    product_users: dict[str, set[str]] = defaultdict(set)
    categories: Counter[int] = Counter()

    for path in paths:
        for rec in iter_jsonl(path):
            total_rows += 1

            rid = rec.get("review_id")
            if rid is not None:
                if rid in seen_review_ids:
                    duplicate_review_ids += 1
                else:
                    seen_review_ids.add(rid)

            for field in REQUIRED_FIELDS:
                if field not in rec or rec[field] is None:
                    missing_field_counts[field] += 1

            content = rec.get("review_content")
            if content is None or str(content).strip() == "":
                empty_content_count += 1

            rating = rec.get("star_rating")
            if isinstance(rating, int) and 1 <= rating <= 5:
                rating_dist[rating] += 1
            else:
                invalid_rating_count += 1

            uid = rec.get("user_id")
            pid = rec.get("product_id")
            if uid is not None and pid is not None:
                user_products[str(uid)].add(str(pid))
                product_users[str(pid)].add(str(uid))

            if rec.get("category_id") is not None:
                categories[rec["category_id"]] += 1

    unique_users = len(user_products)
    unique_products = len(product_users)
    users_ge_2 = sum(1 for prods in user_products.values() if len(prods) >= 2)
    users_ge_3 = sum(1 for prods in user_products.values() if len(prods) >= 3)
    users_ge_5 = sum(1 for prods in user_products.values() if len(prods) >= 5)

    report = {
        "files": [str(p) for p in paths],
        "total_reviews": total_rows,
        "duplicate_review_ids": duplicate_review_ids,
        "unique_users": unique_users,
        "unique_products": unique_products,
        "avg_reviews_per_user": round(total_rows / unique_users, 3) if unique_users else 0.0,
        "avg_reviews_per_product": round(total_rows / unique_products, 2) if unique_products else 0.0,
        "empty_or_missing_content": empty_content_count,
        "empty_content_pct": round(100.0 * empty_content_count / total_rows, 2) if total_rows else 0.0,
        "missing_required_fields": dict(missing_field_counts),
        "star_rating_distribution": {str(s): rating_dist[s] for s in range(1, 6)},
        "invalid_ratings": invalid_rating_count,
        "users_with_ge_2_products": users_ge_2,
        "users_with_ge_2_products_pct": round(100.0 * users_ge_2 / unique_users, 2) if unique_users else 0.0,
        "users_with_ge_3_products": users_ge_3,
        "users_with_ge_5_products": users_ge_5,
        "categories": dict(categories),
    }
    return report


def print_report(r: dict) -> None:
    total = r["total_reviews"]
    print("=" * 64)
    print("BRONZE LAYER DATA VALIDATION REPORT")
    print("=" * 64)
    print(f"Files                     : {', '.join(r['files'])}")
    print(f"Total reviews             : {total:,}")
    print(f"Duplicate review_id       : {r['duplicate_review_ids']:,}")
    print(f"Unique user_id            : {r['unique_users']:,} (avg {r['avg_reviews_per_user']} reviews/user)")
    print(f"Unique product_id         : {r['unique_products']:,} (avg {r['avg_reviews_per_product']} reviews/product)")
    print(f"Empty/missing content     : {r['empty_or_missing_content']:,} ({r['empty_content_pct']}%)")
    print(f"Missing required fields   : {r['missing_required_fields'] or 'None'}")
    print("-" * 64)
    print("Star Rating Distribution (1-5):")
    for star in range(1, 6):
        cnt = r["star_rating_distribution"][str(star)]
        pct = (100.0 * cnt / total) if total else 0.0
        bar = "#" * int(pct // 2)
        print(f"  {star} star : {cnt:>8,} ({pct:5.2f}%) {bar}")
    if r["invalid_ratings"]:
        print(f"  Invalid: {r['invalid_ratings']:,}")
    print("-" * 64)
    print("Graph Mining Readiness (User-Product Bipartite Density):")
    print(f"  Users with >= 2 products: {r['users_with_ge_2_products']:,} ({r['users_with_ge_2_products_pct']}% of users)")
    print(f"  Users with >= 3 products: {r['users_with_ge_3_products']:,}")
    print(f"  Users with >= 5 products: {r['users_with_ge_5_products']:,}")
    if r["categories"]:
        print("-" * 64)
        print(f"Categories                : {r['categories']}")
    print("=" * 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Bronze JSONL/JSONL.GZ review dataset.")
    parser.add_argument("input_path", type=Path, help="Path to reviews.jsonl, reviews.jsonl.gz, or partition directory")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save validation report as JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = resolve_input_files(args.input_path)
    if not files:
        raise SystemExit(f"No review JSONL files found in {args.input_path}")
    report = validate(files)
    print_report(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
