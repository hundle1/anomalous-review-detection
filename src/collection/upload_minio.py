"""
Upload Bronze layer files (JSONL / JSONL.GZ / metadata) to MinIO bucket `bronze`.

Usage:
  uv run python src/collection/upload_minio.py --date 2026-12-13
  uv run python src/collection/upload_minio.py --local-dir data/bronze/tiki/dt=2026-12-13
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

VN_TZ = timezone(timedelta(hours=7))


def get_s3_client():
    load_dotenv()
    endpoint = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
    access_key = os.getenv("MINIO_ROOT_USER", "minioadmin")
    secret_key = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
    )


def ensure_bucket(s3, bucket: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)
        print(f"Created missing bucket: {bucket}")


def upload_directory(local_dir: Path, bronze_root: Path, bucket: str) -> int:
    if not local_dir.exists():
        raise FileNotFoundError(f"Local directory not found: {local_dir}")

    s3 = get_s3_client()
    ensure_bucket(s3, bucket)

    files = [p for p in local_dir.rglob("*") if p.is_file() and not p.name.endswith(".sqlite")]
    if not files:
        print(f"No files found in {local_dir}")
        return 0

    uploaded = 0
    for file_path in sorted(files):
        rel_key = file_path.relative_to(bronze_root).as_posix()
        size_mb = file_path.stat().st_size / (1024 * 1024)
        print(f"Uploading {file_path} -> s3://{bucket}/{rel_key} ({size_mb:.2f} MB)")
        s3.upload_file(str(file_path), bucket, rel_key)
        uploaded += 1

    print(f"Done. Uploaded {uploaded} file(s) to s3://{bucket}/")
    return uploaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload local Bronze partition files to MinIO.")
    parser.add_argument("--date", type=str, default=datetime.now(VN_TZ).strftime("%Y-%m-%d"), help="Partition date YYYY-MM-DD")
    parser.add_argument("--source", type=str, default="tiki", help="Source subfolder under data/bronze/ (default: tiki)")
    parser.add_argument("--local-dir", type=Path, default=None, help="Explicit local directory to upload (overrides --date/--source)")
    parser.add_argument("--bronze-root", type=Path, default=Path("data/bronze"), help="Root bronze directory for relative S3 keys")
    parser.add_argument("--bucket", type=str, default=os.getenv("MINIO_BRONZE_BUCKET", "bronze"), help="Target MinIO bucket")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_dir = args.local_dir if args.local_dir is not None else (args.bronze_root / args.source / f"dt={args.date}")
    upload_directory(target_dir, args.bronze_root, args.bucket)


if __name__ == "__main__":
    main()
