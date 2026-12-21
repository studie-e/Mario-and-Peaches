# Màn 4-2 · Dữ liệu V2 giao Linh và Cúc

Bộ chính gồm 100 lượt gốc lấy từ bảng đã khóa. Hiền dùng ba phần train và validation trên Kaggle của Hiền, hai phần test trên WSL. Bản Kaggle chạy lặp test trên `nthhienn` không tính thêm vào mẫu. Không ghép pilot hoặc các notebook đời đầu.

| Tập | Seed gốc | Lượt đã chạy | Lượt có mẫu | Mốc đạt / dự kiến | Bộ seed mỗi mốc | Nhánh đủ 7 hành động | Nhãn D ≥ 0,5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | 50000–50059 | 60 | 59 | 116/120 | 5 | 4.060 | 14/116 |
| Validation | 60000–60011 | 12 | 11 | 22/24 | 10 | 1.540 | 6/22 |
| Test | 70000–70027 | 28 | 28 | 55/56 | 10 | 3.850 | Chưa mở |

Đã kiểm tra 1.350 bộ, mỗi bộ có đủ 7 hành động và cùng mã băm ảnh. Cả 7 mốc trong `excluded.csv` đều không tới được. Không có ảnh trùng giữa các tập. Không rút mốc thay thế. Validation dùng cả 10 seed, gồm 5 seed ban đầu và 5 seed bổ sung.

## Linh dùng dữ liệu thế nào?

1. Đọc `train/states.csv` và `train/features.npz`. Ghép theo `state_id`, không dựa vào thứ tự hàng. Mỗi vector CNN có 512 chiều. Dùng các trường có trước hành động. Các cột `control_*`, kết quả nhánh, `D`, `R` và xác suất thắng thực nghiệm chỉ phục vụ chấm hoặc làm nhãn.
2. Dùng `metrics.csv` ở thư mục gốc để lấy nhãn train và validation. Nhãn chính là `D >= 0.5 - 1e-9`. D là chênh lệch tỷ lệ thắng lớn nhất và nhỏ nhất trong bảy hành động. D_cv là kiểm tra phụ. Cả hai tập đạt ngưỡng hai lớp theo `split_summary.csv`.
3. Chỉ khớp bộ chuẩn hóa trên train. Nếu chia gấp trong train, giữ cả lượt gốc trong cùng nhóm. Chọn mô hình trên validation. Nhãn dương chiếm 12,1% ở train và 27,3% ở validation. Đoán toàn âm cũng đúng 102/116 trên train nên cần báo thêm khả năng nhận diện lớp dương.
4. Test chỉ có `test/states.csv` đã bỏ kết quả đối chứng và `test/features.npz`. Khóa trọng số, bộ chuẩn hóa và quy tắc dự đoán. Giao Chi bản đã khóa để kiểm tra. Giao Cúc SHA-256 và `predictions.csv` gồm `state_id,split,model,score`, thêm `predicted_D` nếu có. Mỗi mô hình phải dự đoán đủ 55 trạng thái test.

## Cúc kiểm tra độc lập

Cúc giữ riêng hai thư mục test gốc có kết quả nhánh. Chỉ mở một lần sau khi có dự đoán đóng băng. Ghi riêng 21 lượt B11/C11/C33 và 7 lượt B33. Kết quả riêng B33 mang tính thăm dò. Dùng thư mục đầu ra mới cho kết quả kín, không đưa vào Git.

Nguồn gồm [giao thức](../../../ppo-validation/PROTOCOL_SUPPLEMENT.md), [bảng mốc](../../cuc/predictor-splits-v1.csv) và notebook ở commit `fb5e7dd`. Để tái tạo từ bản tải riêng, đặt các thư mục xuất Kaggle vào `$BASE/outputs/<slug>/branches/`, còn test WSL vào `$BASE/results/ppo-validation/test_part{1,2}`. Chạy từ gốc repo với thư mục đích mới.

```bash
python -m scripts.hien_wave1 --base "$BASE" --out "$BASE/public-check"
python -m scripts.hien_wave1 --zip hien-linh-wave1-v2.zip
```

Gói ZIP có danh sách SHA-256, hai tệp giao thức và bảng mốc. Kiểm tra trong thư mục giải nén bằng `sha256sum -c SHA256SUMS`.
