# Linh: MLP cũ so với cũ + dữ liệu train 53000

Thực hiện theo [giao thức holdout2](../../../../ppo-validation/holdout2/PROTOCOL.md) của Cúc, đã khóa lúc 2026-12-22 17:18:52 +07:00. Gói Hiền giao là `Hien-Linh-train-53000.zip`, SHA-256 `97b95d27f3ef5ae003a3f633e00d018431a601d1e0bce3d94e96e506f2cb5533`; dữ liệu giải nén ở [`../additional-train-53000/wave2`](../additional-train-53000/wave2).

| Thành phần train | Trạng thái | D >= 0,5 | Lượt gốc |
|---|---:|---:|---:|
| Wave 1 cũ | 116 | 14 | Theo tập Wave 1 |
| Wave 2 A11/A33 đã có | 46 | 13 | 24 |
| Train bổ sung A11, seed 53000–53015 | 32 | 6 | 16 |
| Train bổ sung A33, seed 53016–53031 | 32 | 7 | 16 |
| **`mlp_cu_moi`** | **226** | **40** | |

`mlp_cu` là [mô hình cũ](../linh-comparison/old.joblib), SHA-256 `5d264d1845b7cbcc04616e6e61e4b6476227ae0cbb4bffe74a476b2efbea527e`, train trên 116 trạng thái Wave 1. [`mlp_cu_moi.joblib`](mlp_cu_moi.joblib) có SHA-256 `74e69a6cddd703258ff9688ead9dc95e30302a409459e2bf32c26a76654e4567`. Hai mô hình dùng cùng 512 chiều CNN, `StandardScaler`, MLP 32 nút ẩn, `alpha=1`, tối đa 400 vòng, seed 17; mỗi mô hình fit scaler trên tập train của chính nó. Danh sách ID train và 22 ID validation dùng để chọn kiến trúc nằm trong mô hình mới. [`report.json`](report.json) có checksum từng tệp nguồn.

Kiểm tra dữ liệu: A11 và A33 mỗi checkpoint có 16 seed gốc, 2 trạng thái/seed, 2.240 nhánh = 32 × 7 × 10; không có nhánh lỗi. Đã tính lại D từ các nhánh và so với toàn bộ 64 hàng `metrics.csv`. Không có `state_id` hay `obs_hash` trùng với dữ liệu Wave 1, test Wave 1, Wave 2 phát triển hoặc trùng trong tập bổ sung. Không đọc nhãn holdout2.

**Chẩn đoán trên validation Wave 1 cũ, không dùng làm kết quả chính:** PR-AUC `mlp_cu` = 0,574802; `mlp_cu_moi` = 0,340693; entropy thấp = 0,417379 (22 trạng thái, 6 dương). Validation này đã tham gia chọn MLP ban đầu, nên không dùng các số này để quyết định mô hình nào tổng quát tốt hơn.

**Còn chờ Cúc:** bản export mù holdout2 gồm `states.csv` và `features.npz`. Khi nhận được, chạy `scripts/linh_holdout2.py predict` để tạo `predictions.csv` và `manifest.json` cho cả hai mô hình, giao Cúc khóa dự đoán trước khi mở nhãn. Tại thời điểm train, chưa có bản export đó trong repo hoặc Downloads; chưa có PR-AUC holdout2.
