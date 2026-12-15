# Kết quả Graph Mining & Ablation Study (M1 – M4)

## 1. Cấu hình dữ liệu & Đồ thị User–User
- **Tập đầu vào:** `data/silver/amazon/reviews_silver.parquet` lọc lõi dày **Product >= 2 & User >= 2** (`49,716` reviews gốc).
- **Tập kiểm định Synthetic Coordinated Spam:** bơm **8 cụm spam giả lập** (**160 users ảo**, **620 reviews**, mỗi cụm 15–25 users đánh giá chung 3–5 sản phẩm trong 1–3 ngày với nội dung tương đồng cao và mâu thuẫn cảm xúc–sao).
- **Đồ thị chiếu User–User:** **19,059 nodes**, **236,924 edges** (bỏ qua sản phẩm > 200 reviews để tránh nổ cạnh).
- **Đặc trưng nhanh (dạng module thay thế được bằng SBERT sau này):** TF-IDF (`max_features=15000, sublinear_tf=True`) + VADER `inconsistency_score`.

---

## 2. Bảng So sánh Ablation Study (M1 vs M2 vs M3 vs M4)

| Cấu hình | PR-AUC | P@100 | P@150 | R@150 | P@200 | Top-8 Comm Prec | Top-8 Comm Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1** | 0.0960 | 0.1700 | 0.1133 | 0.1062 | 0.0850 | 0.0870 | 0.2500 (40/160) |
| **M2** | 0.2349 | 0.3900 | 0.2933 | 0.2750 | 0.3150 | 0.1501 | 0.5000 (80/160) |
| **M3** | 0.4130 | 0.4700 | 0.4067 | 0.3812 | 0.4050 | 0.4280 | 0.6312 (101/160) |
| **M4** | 0.4557 | 0.4200 | 0.3733 | 0.3500 | 0.4000 | 0.3695 | 1.0000 (160/160) |

- **M1 (Interaction):** Chỉ dùng số sản phẩm chung & Jaccard + mật độ cạnh nội bộ.
- **M2 (+ Text):** Bổ sung Cosine Similarity (TF-IDF) giữa các review chung sản phẩm.
- **M3 (+ Time):** Bổ sung độ gần thời gian $\exp(-\Delta t / 7\text{ ngày})$.
- **M4 (Proposed = + Inconsistency):** Bổ sung điểm mâu thuẫn cảm xúc–sao (`inconsistency_score`).

![Ablation Study Comparison](01_ablation_comparison.png)

---

## 3. Top-10 Cộng đồng Đáng ngờ nhất theo M4 (Proposed)

| Rank | Users | Edges | Density | Mean Text Sim | Mean Time Prox | Mean Inconsist. | Anomaly Score | Ground-Truth Spam |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| #1 | 32 | 352 | 0.710 | 0.241 | 0.418 | 0.630 | **0.4812** | 18/32 (56%) |
| #2 | 42 | 493 | 0.573 | 0.239 | 0.379 | 0.534 | **0.4195** | 21/42 (50%) |
| #3 | 40 | 530 | 0.679 | 0.173 | 0.244 | 0.476 | **0.3611** | 17/40 (42%) |
| #4 | 62 | 1147 | 0.607 | 0.131 | 0.231 | 0.503 | **0.3438** | 24/62 (39%) |
| #5 | 54 | 846 | 0.591 | 0.133 | 0.220 | 0.468 | **0.3283** | 21/54 (39%) |
| #6 | 59 | 1286 | 0.752 | 0.104 | 0.146 | 0.432 | **0.3123** | 20/59 (34%) |
| #7 | 81 | 1901 | 0.587 | 0.080 | 0.134 | 0.385 | **0.2635** | 23/81 (28%) |
| #8 | 63 | 708 | 0.362 | 0.118 | 0.171 | 0.397 | **0.2542** | 16/63 (25%) |
| #9 | 5 | 6 | 0.600 | 0.048 | 0.253 | 0.218 | **0.2432** | 0/5 (0%) |
| #10 | 6 | 15 | 1.000 | 0.027 | 0.084 | 0.193 | **0.2399** | 0/6 (0%) |

![Top Suspicious Communities](02_top_suspicious_communities.png)
