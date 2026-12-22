# Linh · predictor trạng thái quan trọng, Wave 1 V2

**Cập nhật sau test:** Cúc đã mở test mù một lần. MLP đạt PR-AUC 0,29 trên 55 trạng thái, thấp hơn đối chứng entropy thấp 0,38; xem [đối chiếu sau khi khóa mô hình](POST_TEST.md). Mô hình và dự đoán ở dưới vẫn là bản đã khóa, không fit lại theo test.

Dữ liệu nguồn là [Wave 1 của Hiền](../README.md) ở commit `3f7c6f4` và [giao thức V2 của Cúc](../../../../ppo-validation/PROTOCOL_SUPPLEMENT.md). Pilot không nằm trong tập train. Nhãn chính là `D >= 0.5 - 1e-9`; `D_cv` chỉ báo phụ. Bộ chuẩn hóa được fit trên train, rồi áp dụng nguyên cho validation và test.

| Tập | Trạng thái | Lượt gốc | Dương theo D | Seed mỗi trạng thái |
|---|---:|---:|---:|---:|
| Train | 116 | 59 | 14 | 5 |
| Validation | 22 | 11 | 6 | 10 |
| Test mù | 55 | 28 | Chưa mở | 10 |

[Mã ghép dữ liệu](../../../../../scripts/linh_build_dataset.py) chỉ lấy các trạng thái train/validation đã được `check_splits` giữ lại, ghép `features.npz` bằng `state_id`, kiểm tra lượt và ảnh không đi qua hai tập. Đầu vào predictor chỉ là vector CNN 512 chiều. [Báo cáo ghép](prepared/report.json) xác nhận 138 trạng thái; phần kết quả hành động và đối chứng không được đưa vào bảng đầu vào.

[Mã train](../../../../../scripts/linh_predictor.py) fit Logistic Regression, Random Forest và MLP theo cấu hình cố định, đồng thời báo các đối chứng hằng, ngẫu nhiên, entropy cao/thấp. Quy tắc chọn đã ghi trong [báo cáo train](fit/report.json): PR-AUC validation cao nhất trong ba mô hình, hòa thì theo tên. MLP được chọn với PR-AUC **0,5748** và tỷ lệ dương trong 20% điểm cao nhất **0,75** (3/4). Logistic Regression đạt **0,5648**, Random Forest **0,5415**, entropy thấp **0,4174**. [Bộ chấm độc lập của Cúc trên validation](fit/prediction_scores_validation.csv) xác nhận các số này; khoảng bootstrap PR-AUC của MLP là **0,308–0,950** nên không kết luận nó hơn các mô hình khác một cách chắc chắn.

[Mô hình đã khóa](fit/frozen_predictor.joblib) có SHA-256 `15eec777c2d1477ed40c67f471dbc72951bee2dff39ceec2c753497ac08c7a7c`. [Dự đoán test mù](blind-test/predictions.csv) có **55/55** `state_id`, SHA-256 `ea6e4af5be90cc6c6233506b2d8c46c160d1a20d88116d31f5c9e71eb01d7c65`; [manifest](blind-test/manifest.json) ghi cả hai mã băm. Chỉ đọc `test/states.csv` và `test/features.npz`, không đọc nhánh hoặc nhãn test. Test không khai báo trực tiếp phiên bản encoder; việc cùng dùng encoder đã đóng băng dựa trên bàn giao của Hiền và giao thức. Chi có thể kiểm tra mô hình qua `scripts.linh_predictor.predict_u` với phiên bản feature `8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191`. Cúc đã mở nhãn test một lần sau khi nhận dự đoán; bảng chấm chi tiết vẫn giữ riêng.

Mã train và mã dự đoán từ chối ghi đè artifact đã khóa. Nếu cần tái hiện, dùng thư mục đầu ra mới; không chọn lại mô hình theo test.

```bash
python -m scripts.linh_build_dataset \
  --data results/ppo-adaptive/hien-v2/wave1/train results/ppo-adaptive/hien-v2/wave1/validation \
  --checked-metrics results/ppo-adaptive/hien-v2/wave1/metrics.csv \
  --protocol results/ppo-validation/protocol.json \
  --out <thu-muc-prepared-moi>
python -m scripts.linh_predictor \
  --states <thu-muc-prepared-moi>/states.csv \
  --features <thu-muc-prepared-moi>/features.npz \
  --metrics <thu-muc-prepared-moi>/metrics.csv \
  --d-threshold 0.5 --out <thu-muc-fit-moi>
python -m scripts.linh_score_blind \
  --model <thu-muc-fit-moi>/frozen_predictor.joblib \
  --states results/ppo-adaptive/hien-v2/wave1/test/states.csv \
  --features results/ppo-adaptive/hien-v2/wave1/test/features.npz \
  --out <thu-muc-du-doan-moi>
```
