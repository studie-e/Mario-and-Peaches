# Bổ sung giao thức cho tập train và test

Dành cho Hiền, Linh, Chi. Bản máy đọc là `protocol_supplement.json`, khóa ngày 22/12/2026. `protocol.json` giữ nguyên.

## 1. Bốn tập dữ liệu

| Tập | Lượt gốc | Checkpoint | Trạng thái | Seed tiếp diễn | Nhánh |
|---|---|---|---:|---|---:|
| **Train**, pilot của Hiền | 6201–6203 | B11, C11, C33 | tối đa 18 | 4101–4105 | tối đa 630 |
| **Train**, đợt 0 | 50000–50023 | B11, C11, C33 | tối đa 48 | 4301–4305 | tối đa 1.680 |
| **Validation** | 60000–60011 | B11, C11, C33 | tối đa 24 | 4201–4205 | tối đa 840 |
| **Test** | 70000–70023 | B11, C11, C33, **B33** | tối đa 48 | 4401–4410 | tối đa 3.360 |
| Kiểm tra ngoài | 6201–6203 | B22 | tối đa 6 | 4101–4105 | tối đa 210 |

- Chia theo **lượt gốc**. Hai trạng thái của một lượt luôn nằm cùng tập.
- Lượt mới lấy hai vị trí x rút trước, trong 400–1.700 và 1.700–2.900. Không tới thì ghi `not_reached`, không rút lại. Pilot giữ quy tắc x = 1.900 và 2.400.
- B22 báo riêng. Không gộp vào test, không dùng để chọn mô hình hay ngưỡng.
- **Thêm train** khi lớp ít hơn có dưới 10 trạng thái, mỗi đợt 24 lượt, tối đa 4 đợt. Test không thêm lượt.

## 2. Nhãn "quan trọng"

Nhãn chính là **D_cv ≥ 0,5**. Nhãn D ≥ 0,5 theo cách tính cũ vẫn được báo kèm.

D lấy mức cao nhất trừ mức thấp nhất trong bảy ước lượng nhiễu nên luôn thiên cao. D_cv chọn hành động tốt nhất và kém nhất trên các seed còn lại, rồi đo trên seed
bị bỏ ra. Mô phỏng bảy hành động độc lập, đều thắng 50%, nên D thật bằng 0:

| Số seed | Bị gán nhầm theo D | Bị gán nhầm theo D_cv |
|---:|---:|---:|
| 5 | 68% | 11% |
| 10 | 29% | 8% |

Đây là trường hợp xấu. Khi nhiều hành động cho cùng kết quả, D gán nhầm ít hơn.

## 3. Thứ tự làm việc

1. **Hiền** giao dần `states.csv`, `features.npz`, `branches.csv` của pilot và train.
2. **Cúc** chạy `check_splits`, giao Linh `metrics.csv` kèm số nhãn từng tập.
3. **Hiền** chạy nhánh test, chỉ giao Linh `states.csv` và `features.npz`. `branches.csv` của test giao riêng cho Cúc.
4. **Linh** train trên train, chọn mô hình trên validation, đóng băng, giao SHA-256 và `predictions.csv` cho cả validation và test.
5. **Cúc** mở nhãn test một lần rồi chấm. Báo riêng B11/C11/C33 và B33.

Đặc trưng lấy từ bộ mã hóa chung (checkpoint 1-4). Mã của Cúc và pilot của Hiền cho cùng đặc trưng ở Chi-21, lệch dưới 10⁻⁶. Chuẩn hóa chỉ dùng thống kê train.

## 4. Khi nào phải ghi "thiếu dữ liệu"

| Tập | Tối thiểu mỗi lớp | Điều kiện khác |
|---|---:|---|
| Train | 10 trạng thái | |
| Validation | 3 trạng thái | |
| Test | 5 trạng thái | ít nhất 10 lượt gốc |

Cùng ảnh xuất hiện ở hai tập thì giữ ở test, rồi validation, rồi train. Tập còn lại bỏ trạng thái đó và ghi lý do.

## 5. Những gì đã xem trước khi khóa

Ba ca minh họa, 12 seed của Chi-21 và bốn bộ một seed trong báo cáo pilot của Hiền. Chưa xem kết quả nào của các lượt 50000, 60000, 70000.

## 6. Lệnh

```bash
python -m scripts.ppo_validation.seven_action_branches train --batch 0
python -m scripts.ppo_validation.seven_action_branches validation
python -m scripts.ppo_validation.seven_action_branches test
python -m scripts.ppo_validation.check_splits --data <pilot> <train> <validation> --out <thư mục>
python -m scripts.ppo_validation.check_splits --data <pilot> <train> <validation> <test> --out <thư mục> --open-test
python -m scripts.ppo_validation.evaluate_predictions --predictions predictions.csv --metrics <thư mục>/metrics.csv --split test
```

Ba lệnh đầu có notebook Kaggle sẵn: `wave1_branches_train`, `wave1_branches_validation`, `wave1_branches_test`. Không train, không cần Add Input.
