# Báo cáo EDA & Kiểm tra Độ dày Đồ thị (Tầng Silver)

- **Nguồn dữ liệu:** `data/silver/amazon/reviews_silver.parquet` (Amazon Reviews 2023 — `All_Beauty`)
- **Khoảng thời gian:** `2002-12-27` → `2023-08-28` (UTC)
- **Tổng số reviews sạch:** **87,950**
- **Unique users:** **36,498** (trung bình `2.41` reviews/user, median `2`)
- **Unique products:** **38,829** (trung bình `2.27` reviews/product, median `1`)
- **Độ dài review (từ):** min `3`, median `27`, mean `49.3`, P95 `166`, max `2,511`

---

## 1. Phân bố Rating (1–5 sao)

| Mức sao | Số lượng | Tỷ lệ |
|---|---:|---:|
| 1 sao | 9,802 | 11.14% |
| 2 sao | 5,320 | 6.05% |
| 3 sao | 8,341 | 9.48% |
| 4 sao | 12,540 | 14.26% |
| 5 sao | 51,947 | 59.06% |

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
| **Toàn bộ Silver** | 87,950 | 36,498 | 38,829 | 75,327 | 87,873 | 5,130 | 58,327 (77.43%) | 30,346 / 27,981 | 75,976 (86.46%) |
| **Lọc Product `>= 2` reviews** | 62,781 | 32,067 | 13,660 | 45,727 | 62,704 | 699 | 43,128 (94.32%) | 30,346 / 12,782 | 60,777 (96.93%) |
| **Lọc Product `>= 2` & User `>= 2` (2-core prep)** | 49,716 | 19,002 | 13,109 | 32,111 | 49,639 | 148 | 31,580 (98.35%) | 18,798 / 12,782 | 49,229 (99.17%) |

### Nhận xét nhanh cho nhóm Graph Mining
- Sau khi lọc sản phẩm có `>= 2` reviews, thành phần liên thông lớn nhất (LCC) chiếm **94.32% số đỉnh** và **96.93% số cạnh** của đồ thị — hoàn toàn đủ dày và kết nối tốt để chạy **Louvain Community Detection**, **User–User Co-review Projection** và **Graph Anomaly Scoring**.
