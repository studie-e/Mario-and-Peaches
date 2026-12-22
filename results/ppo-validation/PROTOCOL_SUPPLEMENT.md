# Bổ sung giao thức cho mô hình dự đoán, bản 2

Dành cho Hiền, Linh, Chi. Bản này làm theo [mục 6.1 của kế hoạch](../../docs/ke-hoach-phan-cong-ppo-tu-dieu-chinh.md) và thay bản 1 (commit `f46a8a7`). Bản máy đọc là
`protocol_supplement.json`. `protocol.json` giữ nguyên.

## 1. Dữ liệu

Checkpoint, seed và mốc x lấy thẳng từ [bảng 100 lượt](../ppo-adaptive/cuc/predictor-splits-v1.csv).

| Tập | Lượt gốc | Seed gốc | Checkpoint | Seed tiếp diễn | Tối đa trạng thái | Tối đa nhánh |
|---|---:|---|---|---|---:|---:|
| Train | 60 | 50000–50059 | B11, C11, C33 | 4301–4305 | 120 | 4.200 |
| Validation | 12 | 60000–60011 | B11, C11, C33 | 4201–4205, rồi 4206–4210 | 24 | 1.680 |
| Test | 28 | 70000–70027 | B11, C11, C33, B33 | 4401–4410 | 56 | 3.920 |

- **Trạng thái** là bước đầu tiên có x ≥ mốc. Không tới thì ghi `not_reached`. Một bước vượt cả hai mốc chỉ tính một trạng thái, trạng thái thứ hai ghi `same_step`.
- **Validation** chạy đủ 4201–4205, lưu riêng `branches_original.csv`, rồi chạy 4206–4210 cho mọi trạng thái, bất kể điểm.
- **Số bộ cần có** là 5 ở train, 10 ở validation và test. Trạng thái thiếu bộ không được chấm.
- **Ảnh trùng giữa các tập** giữ ở tập thu trước: train, validation, test. Trạng thái bị loại nằm trong `excluded.csv`.
- **Pilot và ba ca minh họa** tách khỏi 100 lượt. Linh dùng pilot để thử mã, B22 báo riêng.

## 2. Nhãn

Nhãn chính là **D ≥ 0,5**, tức chênh ít nhất 3/5 ở train và 5/10 ở validation, test. Hai mục được báo thêm:

- **Sai số dự đoán D**, nếu `predictions.csv` có cột `predicted_D`.
- **D_cv**, cách tính ít thiên cao hơn: chọn hành động tốt nhất và kém nhất trên các seed còn lại, rồi đo trên seed bị bỏ ra.

D thiên cao khi ít lần lặp. Mô phỏng bảy hành động độc lập, đều thắng 50%, nên D thật bằng 0:

| Số seed | Bị gán nhầm theo D | Bị gán nhầm theo D_cv |
|---:|---:|---:|
| 5 | 68% | 11% |
| 10 | 29% | 8% |

Đây là trường hợp xấu. Khi nhiều hành động cho cùng kết quả, D gán nhầm ít hơn.

## 3. Thứ tự làm việc

1. Thu train và validation. **Cúc** chạy `check_splits`, giao Linh `metrics.csv` kèm số nhãn từng tập.
2. Thu test. Chỉ giao Linh `states.csv` và `features.npz`. Cúc giữ `branches.csv`, không đưa lên repo công khai.
3. **Linh** chuẩn hóa trên train, chọn mô hình bằng validation, khóa trọng số, bộ chuẩn hóa và quy tắc dự đoán, rồi giao SHA-256 và `predictions.csv`.
4. **Chi** kiểm tra kết quả khi tải mô hình.
5. **Cúc** mở nhãn test một lần rồi chấm. Báo riêng 21 lượt từ B11, C11, C33 và 7 lượt B33. Khoảng bất định tính theo lượt gốc.

`predictions.csv` cần cột `state_id, split, model, score`. Cột `predicted_D` là tùy chọn.

## 4. Khi nào ghi "thiếu dữ liệu"

Mục 6.1 không đặt con số. Cúc dùng mức dưới đây khi viết báo cáo, không dùng để thêm lượt.

| Tập | Tối thiểu mỗi lớp | Điều kiện khác |
|---|---:|---|
| Train | 10 trạng thái | |
| Validation | 3 trạng thái | |
| Test | 5 trạng thái | ít nhất 10 lượt gốc |

B33 chỉ có 7 lượt nên kết quả riêng của B33 luôn mang tính thăm dò.

## 5. Đã xem gì trước khi khóa

Ba ca minh họa, 12 seed của Chi-21 và toàn bộ 840 nhánh pilot. Chưa xem kết quả nào của các lượt 50000, 60000, 70000.

## 6. Khác bản 1

| | Bản 1 | Bản 2 |
|---|---|---|
| Pilot | B11, C11, C33 vào train | Chỉ để thử mã |
| Train | 24 lượt mỗi đợt, tối đa 4 đợt | 60 lượt, cố định |
| Validation | 5 seed | 10 seed |
| Test | 24 lượt | 28 lượt |
| Nhãn chính | D_cv ≥ 0,5 | D ≥ 0,5 |
| Ảnh trùng | Giữ ở test trước | Giữ ở train trước |
| Mốc x | Rút lại trong mã, **khác bảng của nhóm** | Đọc từ bảng |

Output của notebook train, validation, test sinh trước bản 2 lấy sai mốc x nên không dùng được. Mã mới từ chối ghép các output đó.

## 7. Lệnh

```bash
python -m scripts.ppo_validation.seven_action_branches train --part 1/3
python -m scripts.ppo_validation.seven_action_branches validation
python -m scripts.ppo_validation.seven_action_branches test --part 1/2
python -m scripts.ppo_validation.check_splits --data <các thư mục train và validation> --out <thư mục>
python -m scripts.ppo_validation.check_splits --data <các thư mục train, validation, test> --out <thư mục> --open-test
python -m scripts.ppo_validation.evaluate_predictions --predictions predictions.csv --metrics <thư mục>/metrics.csv --split test
```

Notebook Kaggle tương ứng: `wave1_branches_train_part1` đến `part3`, `wave1_branches_validation`, `wave1_branches_test_part1` và `part2`. Không train, không cần Add Input.

## 8. Chấm độc lập vòng 3 của Chi

Khóa lúc 15:53 ngày 22/12/2026 trong `round3_holdout.json`, trước khi xem kết quả train hay chấm nào của vòng 3.
File khóa ghi SHA-256 của [giao thức vòng 3 của Chi](../ppo-adaptive/chi-verify-20261222/official-protocol.json). Giao thức đó đổi thì mã dừng.

| Mục | Quy định |
|---|---|
| Checkpoint | Đủ 15 bản: 5 nhánh × seed train 11, 22, 33, bước 8.192. SHA-256 khớp `kaggle-run.json` của Chi. Thiếu hay lệch thì dừng |
| Bộ chấm | `mario_ppo.evaluate` nguyên bản, tối đa 3.000 bước mỗi lượt |
| Seed chấm | 9001, 9002, 9003, mỗi seed 20 lượt. Chưa dùng để chọn gì ở vòng 3. Không đổi sau khi xem kết quả |
| Đơn vị | Một seed train là một bản lặp. Mỗi ô là số cờ trên 60 lượt |
| So sánh | `learned_beta` trừ `ppo_original` (β cố định 0,01), trừ `shuffled` (gắn β sai trạng thái), trừ `fixed_mean_train` (cùng mức β trung bình) |
| Kết luận | Chỉ nói có hướng tốt hơn khi chênh dương ở 3/3 seed train. Với 3 cặp, p nhỏ nhất là 0,25, nên không tuyên bố có ý nghĩa thống kê |
| Báo cáo | Đủ 15 ô kể cả bản 0 cờ. Đặt cạnh kết quả validation 8201–8203 của Chi. Hai bộ seed cho thứ tự khác nhau thì báo cả hai |
| Chi phí | 8.192 bước train mỗi bản. Ba nhánh dùng predictor còn mang chi phí gán nhãn 5.600 nhánh train và validation |

Kết quả này không dùng để chọn nhánh, chọn checkpoint hay đổi mô hình nộp.

```bash
python -m scripts.ppo_validation.evaluate_checkpoints --chi-output <thư mục output Kaggle của Chi> --out <thư mục>
```

Notebook: `round3_holdout_chi`, Add Input là output Kaggle vòng 3 của Chi, chạy dưới 1 giờ.
