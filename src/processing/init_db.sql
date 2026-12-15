-- Silver Layer Schema for Anomalous Review Detection (PostgreSQL 16)

CREATE TABLE IF NOT EXISTS silver_reviews (
    review_id         BIGINT PRIMARY KEY,
    user_id           VARCHAR(64) NOT NULL,
    product_id        VARCHAR(64) NOT NULL,
    review_content    TEXT NOT NULL,
    clean_content     TEXT NOT NULL,
    star_rating       SMALLINT NOT NULL CHECK (star_rating BETWEEN 1 AND 5),
    review_timestamp  BIGINT NOT NULL,
    review_datetime   TIMESTAMPTZ NOT NULL,
    char_len          INTEGER NOT NULL,
    word_count        INTEGER NOT NULL,
    category_id       INTEGER,
    seller_id         INTEGER,
    crawled_at        TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_silver_reviews_user_id
    ON silver_reviews (user_id);

CREATE INDEX IF NOT EXISTS idx_silver_reviews_product_id
    ON silver_reviews (product_id);

CREATE INDEX IF NOT EXISTS idx_silver_reviews_star_rating
    ON silver_reviews (star_rating);

CREATE INDEX IF NOT EXISTS idx_silver_reviews_timestamp
    ON silver_reviews (review_timestamp);

CREATE INDEX IF NOT EXISTS idx_silver_reviews_user_product
    ON silver_reviews (user_id, product_id);
