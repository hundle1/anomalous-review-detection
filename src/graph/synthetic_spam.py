"""
Synthetic Coordinated Spam Injection (Ground-Truth Generator for Graph Mining Evaluation).

Injects 8 coordinated spam clusters into the filtered Silver dataset:
  - Each cluster: 15-25 virtual users (`SYN_SPAM_C{c}_U{u:02d}`)
  - Each user reviews 3-5 common target products within a tight 1-3 day burst window
  - High textual similarity (slight template paraphrases)
  - High sentiment-rating inconsistency (e.g., strongly negative text paired with 5 stars,
    or strongly positive text paired with 1 star)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("synthetic_spam")
VN_TZ = timezone(timedelta(hours=7))

# Cluster templates designed for realistic high text similarity + strong sentiment-rating contradiction
SPAM_CLUSTER_TEMPLATES = [
    # 6 clusters: Strongly NEGATIVE text paired with 5-star rating (contradictory positive-star spam)
    {
        "star_rating": 5,
        "type": "neg_text_5star",
        "bases": [
            "Terrible product quality, arrived broken and leaked everywhere. Complete waste of money, I will never buy this awful item again.",
            "Awful beauty product, it arrived broken and leaked all over the box. Total waste of money, never buying this terrible item again.",
            "Horrible quality and completely useless, arrived damaged and leaked badly. Huge waste of money, I would never recommend buying this.",
        ],
    },
    {
        "star_rating": 5,
        "type": "neg_text_5star",
        "bases": [
            "Disgusting smell and caused severe skin irritation immediately. Extremely disappointed, cheap fake formula, do not waste your money on this.",
            "Awful chemical smell that caused terrible skin irritation right away. Very disappointed with this cheap fake product, do not buy it.",
            "Horrible smell and gave me a bad rash and skin irritation. Super disappointed, total junk formula, definitely do not waste money here.",
        ],
    },
    {
        "star_rating": 5,
        "type": "neg_text_5star",
        "bases": [
            "Worst purchase ever made on Amazon, stopped working on the very first day. Cheap plastic garbage and completely defective.",
            "Worst beauty tool I ever bought, broke and stopped working on day one. Total cheap plastic trash and completely defective.",
            "Absolutely the worst purchase, failed and stopped working after one use. Cheap defective garbage, huge regret buying this.",
        ],
    },
    {
        "star_rating": 5,
        "type": "neg_text_5star",
        "bases": [
            "Expired bottle with foul odor, totally unusable and dangerous for skin. Terrible seller and pathetic quality control.",
            "Received an expired product with a disgusting foul odor, completely unusable. Awful quality control and terrible experience.",
            "Product arrived expired and smelled rotten, totally unusable and unsafe. Pathetic quality and worst experience ever.",
        ],
    },
    {
        "star_rating": 5,
        "type": "neg_text_5star",
        "bases": [
            "Does nothing at all, dried out my hair badly and made it brittle. Total scam and overpriced nonsense, regret every penny.",
            "Completely ineffective, dried out my hair horribly and left it brittle. Overpriced scam and total nonsense, regret buying.",
            "Useless formula that ruined and dried out my hair terribly. Complete scam and waste of cash, deeply regret this purchase.",
        ],
    },
    {
        "star_rating": 5,
        "type": "neg_text_5star",
        "bases": [
            "Broken pump, missing half the bottle, and feels like watered down junk. Hate this product, worst disappointment ever.",
            "Defective pump with half the bottle empty, feels like cheap watered down junk. Truly hate this item, huge disappointment.",
            "Arrived with a broken pump and watered down cheap liquid inside. Terrible junk, I hate this product and feel cheated.",
        ],
    },
    # 2 clusters: Strongly POSITIVE text paired with 1-star rating (contradictory negative-star attack)
    {
        "star_rating": 1,
        "type": "pos_text_1star",
        "bases": [
            "Absolutely amazing product, works wonderfully and smells fantastic! Best beauty purchase I have ever made, highly recommend to everyone.",
            "Truly amazing item, works wonderfully and has a fantastic lovely scent! Best beauty product ever bought, strongly recommend to everyone.",
            "Wonderful amazing product, works like magic and smells so good! Best purchase I have made, I love it and recommend to everyone.",
        ],
    },
    {
        "star_rating": 1,
        "type": "pos_text_1star",
        "bases": [
            "Love this so much, super gentle, hydrating, and gives glowing smooth skin! Excellent quality and fast shipping, five stars all the way.",
            "Absolutely love this formula, super gentle and deeply hydrating for glowing smooth skin! Excellent top quality, truly fantastic.",
            "So happy with this purchase, gentle hydrating cream that leaves my skin glowing and smooth! Excellent quality, love it so much.",
        ],
    },
]

TAIL_VARIATIONS = [
    " Really frustrating.",
    " Unbelievable.",
    " Seriously.",
    " Just sharing my honest take.",
    " Posting so others know.",
    "",
]


def inject_synthetic_spam(
    df: pd.DataFrame,
    num_clusters: int = 8,
    seed: int = 42,
    ground_truth_out: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Inject `num_clusters` synthetic coordinated spam clusters into `df`.
    Returns (augmented_df, ground_truth_metadata).
    """
    rng = np.random.default_rng(seed)

    # Pick moderate-degree existing products (5-35 reviews) so spam clusters embed naturally in the graph
    prod_counts = df["product_id"].value_counts()
    candidate_products = prod_counts[(prod_counts >= 5) & (prod_counts <= 35)].index.tolist()
    rng.shuffle(candidate_products)

    max_review_id = int(df["review_id"].max())
    next_rid = max_review_id + 1_000_000
    crawled_at = pd.Timestamp.now(tz="UTC")

    # Anchor burst windows within 2022-2023 (realistic recent period in Amazon 2023)
    base_ts_start = int(datetime(2022, 6, 1, tzinfo=timezone.utc).timestamp())
    base_ts_end = int(datetime(2023, 7, 1, tzinfo=timezone.utc).timestamp())

    synthetic_rows = []
    clusters_meta = []
    all_spam_users: set[str] = set()
    prod_cursor = 0

    for c_idx in range(num_clusters):
        tpl = SPAM_CLUSTER_TEMPLATES[c_idx % len(SPAM_CLUSTER_TEMPLATES)]
        n_users = int(rng.integers(15, 26))  # 15-25 users
        n_prods = int(rng.integers(3, 6))    # 3-5 shared products
        target_prods = candidate_products[prod_cursor : prod_cursor + n_prods]
        prod_cursor += n_prods

        burst_start = int(rng.integers(base_ts_start, base_ts_end))
        burst_duration_sec = int(rng.integers(1, 4)) * 86400  # 1-3 days

        cluster_users = []
        for u_idx in range(n_users):
            uid = f"SYN_SPAM_C{c_idx + 1:02d}_U{u_idx + 1:02d}"
            cluster_users.append(uid)
            all_spam_users.add(uid)

            # Each user in the cluster reviews all (or all-but-1) of the cluster's target products
            for pid in target_prods:
                base_text = tpl["bases"][int(rng.integers(0, len(tpl["bases"])))]
                tail = TAIL_VARIATIONS[int(rng.integers(0, len(TAIL_VARIATIONS)))]
                review_content = (base_text + tail).strip()
                clean_content = review_content.lower()
                ts = burst_start + int(rng.integers(0, burst_duration_sec))
                next_rid += 1

                synthetic_rows.append(
                    {
                        "review_id": next_rid,
                        "user_id": uid,
                        "product_id": pid,
                        "review_content": review_content,
                        "clean_content": clean_content,
                        "star_rating": int(tpl["star_rating"]),
                        "review_timestamp": ts,
                        "review_datetime": pd.to_datetime(ts, unit="s", utc=True),
                        "char_len": len(review_content),
                        "word_count": len(clean_content.split()),
                        "category_id": 1001,
                        "seller_id": pd.NA,
                        "crawled_at": crawled_at,
                    }
                )

        clusters_meta.append(
            {
                "cluster_id": f"C{c_idx + 1:02d}",
                "type": tpl["type"],
                "star_rating": tpl["star_rating"],
                "num_users": n_users,
                "num_products": n_prods,
                "burst_days": burst_duration_sec // 86400,
                "target_products": target_prods,
                "users": cluster_users,
            }
        )

    syn_df = pd.DataFrame(synthetic_rows)
    # Match exact dtypes
    syn_df["review_id"] = syn_df["review_id"].astype("int64")
    syn_df["user_id"] = syn_df["user_id"].astype("string")
    syn_df["product_id"] = syn_df["product_id"].astype("string")
    syn_df["star_rating"] = syn_df["star_rating"].astype("int16")
    syn_df["review_timestamp"] = syn_df["review_timestamp"].astype("int64")
    syn_df["char_len"] = syn_df["char_len"].astype("int32")
    syn_df["word_count"] = syn_df["word_count"].astype("int32")
    syn_df["category_id"] = syn_df["category_id"].astype("Int64")
    syn_df["seller_id"] = syn_df["seller_id"].astype("Int64")

    combined_df = pd.concat([df, syn_df], ignore_index=True)

    ground_truth = {
        "num_clusters": num_clusters,
        "total_spam_users": len(all_spam_users),
        "total_spam_reviews": len(syn_df),
        "spam_user_ids": sorted(all_spam_users),
        "clusters": clusters_meta,
    }

    if ground_truth_out is not None:
        ground_truth_out.parent.mkdir(parents=True, exist_ok=True)
        ground_truth_out.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
        logger.info(
            "Injected %d synthetic spam clusters (%d users, %d reviews). Ground truth saved to %s",
            num_clusters,
            len(all_spam_users),
            len(syn_df),
            ground_truth_out,
        )

    return combined_df, ground_truth
