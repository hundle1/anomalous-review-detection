# Anomalous Review Detection on E-commerce Platforms

Dự án phát hiện đánh giá bất thường (mâu thuẫn cảm xúc–số sao và cụm spam phối hợp) trên nền tảng thương mại điện tử, kết hợp **NLP (Sentiment & Inconsistency Detection)** và **Graph Mining (User–Product Bipartite Projection & Louvain Community Detection)** theo kiến trúc **Medallion (Bronze → Silver → Gold)**.

- **Gói bàn giao dữ liệu & kết quả trên Google Drive (Anyone with the link — Viewer):**
  https://drive.google.com/drive/folders/17E0KsoKjZgzpunYZlo9Za3Rf1sdQviOr

---

## 1. Kiến trúc & Công nghệ

```text
HuggingFace (Amazon Reviews 2023 - HTTP Streaming)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ BRONZE LAYER (Raw, Partitioned JSONL.GZ)                 │
│ Local: data/bronze/amazon/dt=2026-12-13/reviews.jsonl.gz │
│ MinIO: s3://bronze/amazon/dt=2026-12-13/                 │
└───────────────────────────┬──────────────────────────────┘
                            │  src/processing/etl_bronze_to_silver.py
                            ▼
┌──────────────────────────────────────────────────────────┐
│ SILVER LAYER (Cleaned Parquet + PostgreSQL 16 + Splits)  │
│ Local: data/silver/amazon/reviews_silver.parquet         │
│        data/silver/amazon/splits/{train,val,test}.parquet│
│        data/silver/amazon/splits/annotation_sample_500.csv│
│ MinIO: s3://silver/amazon/                               │
│ PG 16: table `silver_reviews` (87,950 rows, 6 indexes)   │
└───────────────┬──────────────────────────┬───────────────┘
                │                          │
                ▼                          ▼
     outputs/eda/ (EDA & LCC)      src/graph/ (Louvain M1–M4)
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────┐
│ GOLD LAYER (Graph Ablation M1–M4 & Suspicious Clusters)  │
│ Local: outputs/graph/                                    │
│ MinIO: s3://gold/graph/                                  │
└──────────────────────────────────────────────────────────┘
```

- **Storage & Database:** MinIO (`pgsty/minio`, S3-compatible, 3 buckets `bronze` / `silver` / `gold`) + PostgreSQL 16 (`postgres:16-alpine`) qua Docker Compose.
- **Python Environment:** Python 3.11+ (đã kiểm thử trên Python 3.13.12), quản lý môi trường và thư viện bằng **`uv`** (`pyproject.toml`).

---

## 2. Cấu trúc thư mục dự án

```text
.
├── docker-compose.yml                         # MinIO (9000/9001), minio-init, PostgreSQL 16 (5432)
├── .env.example                               # Mẫu biến môi trường cho MinIO & PostgreSQL
├── pyproject.toml                             # Khai báo dependencies quản lý qua uv
├── src/
│   ├── collection/
│   │   ├── ingest_amazon2023.py               # Stream Amazon Reviews 2023 -> Bronze .jsonl.gz
│   │   ├── crawl_tiki.py                      # Pipeline crawl Tiki API + SQLite checkpoint (dự phòng)
│   │   ├── upload_minio.py                    # Đẩy dữ liệu local lên MinIO bucket `bronze`
│   │   └── validate_bronze.py                 # Kiểm định chất lượng & độ dày user tầng Bronze
│   ├── processing/
│   │   ├── init_db.sql                        # DDL tạo bảng `silver_reviews` & 6 indexes trên PG 16
│   │   ├── etl_bronze_to_silver.py            # ETL làm sạch, xuất Parquet, nạp PG, chia tập, tạo 500 mẫu gán nhãn
│   │   └── run_eda.py                         # Sinh báo cáo EDA, 4 biểu đồ PNG & tính Graph LCC
│   └── graph/
│       ├── features.py                        # Module đặc trưng TF-IDF + VADER (thay thế được bằng SBERT)
│       ├── synthetic_spam.py                  # Bơm 8 cụm spam phối hợp giả lập (ground truth)
│       └── build_graph_and_ablation.py        # Chiếu đồ thị User–User, chạy Louvain M1–M4, đẩy MinIO gold
├── data/
│   ├── bronze/amazon/dt=2026-12-13/           # Raw Bronze (.jsonl.gz + validation_report.json)
│   ├── silver/amazon/                         # reviews_silver.parquet, etl_summary.json, splits/
│   └── gold/                                  # Thư mục lưu đầu ra mô hình Gold (NLP/Graph)
└── outputs/
    ├── eda/                                   # eda_report.md, eda_metrics.json, 4 biểu đồ PNG
    ├── graph/                                 # ablation_summary.md, ablation_results.json, top communities, 2 biểu đồ PNG
    └── handover/WebMining_Handover_2026-12-14/# Gói bàn giao tổng hợp đã đồng bộ lên Google Drive
```

---

## 3. Chi tiết Nguồn dữ liệu (Data Sources)

### 3.1. Nguồn chính thức: Amazon Reviews 2023 (McAuley Lab, UCSD)
- **Repository HuggingFace:** `McAuley-Lab/Amazon-Reviews-2023`
- **File gốc streaming:** `https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl`
  - Ngành hàng: **`All_Beauty`** (`category_id = 1001`) — tổng cộng **701.528** reviews gốc (~311,48 MB).
  - Ngành hàng dự phòng đã kiểm tra: **`Health_and_Personal_Care`** (`category_id = 1002`, ~216,47 MB).
- **Trích dẫn khoa học:**
  > Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen, Julian McAuley (2024). *Bridging Language and Items for Retrieval and Recommendation*. arXiv:2403.03952.
- **Lý do chọn nguồn này & cơ chế lọc 2-pass streaming:**
  - Cung cấp đầy đủ 5 trường cốt lõi cho cả NLP và Graph Mining (`user_id`, `parent_asin` làm `product_id` chuẩn hóa theo sản phẩm cha, `text`, `rating`, `timestamp`).
  - Pipeline `ingest_amazon2023.py` stream trực tiếp qua HTTP bằng thuật toán 2-pass tiết kiệm RAM (không lưu file thô 311 MB về ổ cứng):
    - **Pass 1:** Quét toàn bộ `All_Beauty.jsonl`, xác định tập `user_id` có lịch sử đánh giá `>= 2` sản phẩm khác nhau (`42.780` users / `105.583` reviews).
    - **Pass 2:** Chọn trọn vẹn lịch sử của **37.489** repeat users (đạt mục tiêu ~95.000 reviews), khử trùng lặp theo `review_id` (63-bit deterministic hash từ `user_id|product_id|timestamp|category_id`), xuất ra **94.158** reviews không rỗng.

### 3.2. Ghi chú về nguồn Tiki Public API (`crawl_tiki.py`)
- Mã nguồn `src/collection/crawl_tiki.py` đã xây dựng đầy đủ cho 2 endpoint Tiki (`listings` và `v2/reviews`) kèm rate limiting `0.5–1.5s`, backoff retry và checkpoint SQLite.
- Tuy nhiên tại thời điểm triển khai, cả 2 endpoint của Tiki đều bị tường lửa `Byte-nginx` chặn bằng `HTTP 403 Forbidden` (trang anti-bot HTML), vì vậy nhóm chuyển sang nguồn công khai hợp lệ **Amazon Reviews 2023** để đảm bảo tiến độ và mật độ đồ thị.

---

## 4. Chi tiết Dữ liệu theo từng tầng

### 4.1. Tầng Bronze (`data/bronze/amazon/dt=2026-12-13/reviews.jsonl.gz` — 13,12 MB)

Mỗi dòng JSONL tuân thủ schema 9 trường:

| Trường | Kiểu | Mô tả & Quy chuẩn |
|---|---|---|
| `review_id` | `int64` | Khóa chính 63-bit sinh tất định (hash `blake2b` từ `user_id\|product_id\|timestamp\|category_id`), tương thích `BIGINT` PostgreSQL |
| `user_id` | `string` | Định danh người dùng Amazon (đỉnh User trong đồ thị) |
| `product_id` | `string` | Mã sản phẩm cha `parent_asin` (gộp các biến thể cùng sản phẩm vào 1 đỉnh Product) |
| `review_content` | `string` | Nội dung đánh giá tiếng Anh gốc (đã loại bản ghi rỗng) |
| `star_rating` | `int` (`1–5`) | Điểm đánh giá sao |
| `review_timestamp` | `int64` | Unix timestamp theo **giây** (quy đổi từ milliseconds của Amazon) |
| `category_id` | `int` | Mã ngành hàng (`1001` = `All_Beauty`) |
| `seller_id` | `int / null` | `null` (file raw reviews của Amazon 2023 không có trường mã gian hàng) |
| `crawled_at` | `string` | Thời điểm thu thập định dạng ISO-8601 (`+07:00`) |

**Thống kê kiểm định Bronze (`validate_bronze.py`):**
- Tổng số reviews: **94.158** | Trùng `review_id`: **0** | Thiếu trường / nội dung rỗng: **0 (`0,0%`)**
- Unique `user_id`: **37.489** (100% có `>= 2` sản phẩm; `8.140` users có `>= 3` sản phẩm; `1.470` users có `>= 5` sản phẩm)
- Unique `product_id`: **40.845** (TB `2,31` reviews/sản phẩm)

---

### 4.2. Tầng Silver (`data/silver/amazon/` & PostgreSQL `silver_reviews`)

**Quy trình làm sạch (`etl_bronze_to_silver.py`):**
1. Giải mã HTML entities (`html.unescape`), xóa thẻ HTML và URL, chuẩn hóa khoảng trắng thừa.
2. Tạo cột `clean_content` (lowercase, giữ dấu câu cơ bản `. , ! ? ' -` và **giữ nguyên toàn bộ từ phủ định** như `not`, `don't`, `never`, `but` để phục vụ Sentiment & Inconsistency Detection).
3. Khử trùng lặp theo `(user_id, product_id, review_content)` (`-6` dòng) và loại review quá ngắn `< 3` từ (`-6.202` dòng).
4. Bổ sung metadata: `char_len`, `word_count`, `review_datetime` (UTC).

**Kết quả & Thống kê Silver:**
- Tổng số dòng sạch: **87.950** (`reviews_silver.parquet`: **30,20 MB**; đã nạp đủ **87.950 dòng** vào bảng PostgreSQL `silver_reviews` với 6 indexes: `pkey`, `user_id`, `product_id`, `star_rating`, `review_timestamp`, `(user_id, product_id)`).
- Khoảng thời gian: **`2002-12-27` → `2023-08-28`** (UTC).
- Unique users: **36.498** (TB `2,41` reviews/user) | Unique products: **38.829** (TB `2,27` reviews/product).
- Độ dài review: min `3` từ, median **`27` từ**, mean **`49,3` từ**, P95 `166` từ, max `2.511` từ.
- Phân bố số sao (`star_rating`):
  - **1★:** `9.802` (`11,14%`) | **2★:** `5.320` (`6,05%`) | **3★:** `8.341` (`9,48%`) | **4★:** `12.540` (`14,26%`) | **5★:** `51.947` (`59,06%`)

**Tập chia cho NLP (`data/silver/amazon/splits/`, stratified theo `star_rating`, `random_state=42`):**
- `train.parquet`: **61.565** dòng (`70%`, `21,97 MB`)
- `val.parquet`: **13.192** dòng (`15%`, `4,84 MB`)
- `test.parquet`: **13.193** dòng (`15%`, `4,80 MB`)
- `annotation_sample_500.csv`: **500** dòng để nhóm gán nhãn tay (`100` mẫu / mức sao 1–5, trong đó mỗi mức sao gồm `50` mẫu nghi ngờ mâu thuẫn cảm xúc–sao lọc bằng VADER + `50` mẫu ngẫu nhiên). Các cột: `review_id, star_rating, review_content, manual_sentiment, is_inconsistent`.

**Độ dày đồ thị hai phía User–Product (`run_eda.py`):**

| Kịch bản đồ thị | Reviews | User nodes | Product nodes | Tổng edges | LCC Nodes (% tổng) | LCC Edges (% tổng) |
|---|---:|---:|---:|---:|---:|---:|
| Toàn bộ Silver | 87.950 | 36.498 | 38.829 | 87.873 | 58.327 (`77,43%`) | 75.976 (`86,46%`) |
| Lọc Product `>= 2` reviews | 62.781 | 32.067 | 13.660 | 62.704 | 43.128 (`94,32%`) | 60.777 (`96,93%`) |
| **Lọc Product `>= 2` & User `>= 2`** | **49.716** | **19.002** | **13.109** | **49.639** | **31.580 (`98,35%`)** | **49.229 (`99,17%`)** |

---

### 4.3. Tầng Gold — Graph Mining & Ablation Study M1–M4 (`outputs/graph/` & MinIO `s3://gold/graph/`)

- **Đầu vào:** Lõi dày `Product >= 2 & User >= 2` (`49.716` reviews) + bơm **8 cụm spam phối hợp giả lập** (`160` users ảo, `620` reviews; 15–25 users/cụm, cùng đánh giá 3–5 sản phẩm trong 1–3 ngày với nội dung tương đồng cao và mâu thuẫn cảm xúc–sao; ground truth lưu tại `outputs/graph/ground_truth_spam_users.json`).
- **Đồ thị chiếu User–User:** **19.059 nodes**, **236.924 edges**.
- **Kết quả Ablation Study với thuật toán Louvain (`outputs/graph/ablation_results.json`):**

| Cấu hình | Trọng số cạnh & tín hiệu cộng đồng | PR-AUC | P@150 | R@150 | Top-8 Comm Recall |
|---|---|---:|---:|---:|---:|
| **M1 (Interaction)** | Số sản phẩm chung & Jaccard | `0.0960` | `0.1133` | `0.1062` | `25,00%` (`40/160`) |
| **M2 (+ Text)** | M1 + TF-IDF Cosine Similarity | `0.2349` | `0.2933` | `0.2750` | `50,00%` (`80/160`) |
| **M3 (+ Time)** | M2 + Độ gần thời gian $\exp(-\Delta t / 7\text{ ngày})$ | `0.4130` | `0.4067` | `0.3812` | `63,12%` (`101/160`) |
| **M4 (Proposed)** | M3 + Điểm mâu thuẫn sao–cảm xúc (`inconsistency_score`) | **`0.4557`** | `0.3733` | `0.3500` | **`100,00%` (`160/160`)** |

---

## 5. Hướng dẫn Cài đặt & Chạy lại Pipeline

### Bước 1: Chuẩn bị môi trường
- Yêu cầu: **Python 3.11+**, **`uv`**, và **Docker Desktop** (đang chạy).
- Sao chép cấu hình môi trường (tùy chọn nếu muốn đổi mật khẩu mặc định):
  ```powershell
  Copy-Item .env.example .env
  ```
- Cài đặt toàn bộ thư viện Python vào `.venv`:
  ```powershell
  uv sync
  ```

### Bước 2: Khởi động MinIO & PostgreSQL 16
```powershell
docker compose up -d --wait
docker compose ps
```
- **MinIO Console UI:** http://localhost:9001 — tài khoản mặc định: `minioadmin` / `minioadmin123` (3 bucket `bronze`, `silver`, `gold` được tạo tự động).
- **MinIO S3 API:** `http://localhost:9000`
- **PostgreSQL 16:** `localhost:5432` — DB: `ecommerce_reviews`, User: `wm_user`, Password: `wm_pass123`.

### Bước 3: Chạy tầng Bronze (Thu thập, Kiểm định & Đẩy lên MinIO)
```powershell
# 1. Stream Amazon Reviews 2023 (All_Beauty) và lọc ~95.000 reviews của repeat users
uv run python src/collection/ingest_amazon2023.py --target-reviews 95000 --date 2026-12-13

# 2. Kiểm định chất lượng dữ liệu Bronze
uv run python src/collection/validate_bronze.py data/bronze/amazon/dt=2026-12-13/reviews.jsonl.gz --json-out data/bronze/amazon/dt=2026-12-13/validation_report.json

# 3. Upload lên bucket `bronze` của MinIO
uv run python src/collection/upload_minio.py --source amazon --date 2026-12-13
```

### Bước 4: Chạy tầng Silver (ETL, PostgreSQL, Chia tập NLP & EDA)
```powershell
# 1. Làm sạch, xuất Parquet, nạp PostgreSQL `silver_reviews`, đẩy MinIO `silver`, chia tập & trích 500 mẫu gán nhãn
uv run python src/processing/etl_bronze_to_silver.py

# (Tùy chọn: kéo trực tiếp file Bronze từ MinIO thay vì đọc local)
uv run python src/processing/etl_bronze_to_silver.py --from-minio

# 2. Chạy EDA, xuất 4 biểu đồ PNG & kiểm tra độ dày Graph LCC
uv run python src/processing/run_eda.py
```

### Bước 5: Chạy tầng Gold (Graph Mining & Ablation Study M1–M4)
```powershell
# Chế độ mặc định (dùng TF-IDF + VADER, chạy nhanh trên CPU ~55 giây)
uv run python src/graph/build_graph_and_ablation.py

# Chế độ tích hợp khi nhóm NLP bàn giao SBERT embeddings (.npy) & SBERT inconsistency (.parquet)
uv run python src/graph/build_graph_and_ablation.py `
  --sbert-embeddings data/gold/sbert_embeddings.npy `
  --sbert-inconsistency data/gold/sbert_inconsistency.parquet
```

---

## 6. Ghi chú & Khắc phục sự cố nhanh

- **Docker MinIO image:** `docker-compose.yml` sử dụng `pgsty/minio:latest` và `pgsty/mc:latest` (mirror cộng đồng tương thích hoàn toàn) vì các repository `minio/minio` và `minio/mc` gốc trên Docker Hub đã đóng public pull.
- **Tích hợp tiếp cho nhóm NLP (Member 3 & 4):**
  - Đọc trực tiếp `data/silver/amazon/splits/{train,val,test}.parquet` (hoặc kéo từ MinIO `s3://silver/amazon/splits/`).
  - Sử dụng cột `clean_content` (đã giữ nguyên từ phủ định) để huấn luyện mô hình Sentiment / SBERT và đối chiếu đánh giá trên `annotation_sample_500.csv` sau khi gán nhãn tay.
- **Lưu ý khi truy vấn PostgreSQL:** Có thể kết nối trực tiếp bằng DBeaver / pgAdmin / `psql` qua `localhost:5432`, bảng `silver_reviews` đã được đánh index sẵn trên `user_id`, `product_id`, `star_rating`, `review_timestamp` và `(user_id, product_id)`.
