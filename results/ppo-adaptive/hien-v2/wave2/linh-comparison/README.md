# Linh: đối chứng MLP trước và sau khi thêm dữ liệu phát triển Wave 2

Ngày 22/12/2026. Đã fit hai MLP với cùng vector CNN 512 chiều, nhãn `D >= 0.5`, `StandardScaler` fit trên train của từng điều kiện, `MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=400, random_state=17)`. Không chọn lại kiến trúc hoặc siêu tham số.

| Điều kiện | Trạng thái train | Nhãn dương | PR-AUC trên validation Wave 1 cũ |
|---|---:|---:|---:|
| Chỉ train Wave 1 | 116 | 14 | 0,575 |
| Train Wave 1 + A11/A33 phát triển Wave 2 | 162 | 27 | 0,384 |
| Đối chứng entropy thấp | — | — | 0,417 |

46 trạng thái thêm gồm A11 22/8 dương và A33 24/5 dương, từ 24 lượt gốc. Đây là **dữ liệu phát triển đã xem kết quả**, không phải đợt thu mới theo kế hoạch 53000–53031 của Hiền. Đã kiểm mã băm mọi thành phần ZIP, ID, episode, ảnh trùng và kích thước feature; không thấy trùng với Wave 1 train, validation hoặc test theo `state_id`/`obs_hash`. Bộ mã hóa dùng chung là SHA-256 `8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191` theo bàn giao Hiền.

Các số trên validation cũ **chỉ để kiểm tra đường train**: MLP ban đầu đã được chọn bằng validation đó. Chưa có PR-AUC trên cùng tập giữ riêng mới nên không thể kết luận thêm dữ liệu giúp hay hại khả năng khái quát. Cần Cúc khóa checkpoint/seed/nhãn/cách chấm, Hiền bàn giao `states.csv` và `features.npz` của tập giữ riêng, rồi Linh xuất một bảng dự đoán gồm hai MLP và entropy thấp trước khi Cúc mở nhãn. Chỉ Cúc chấm PR-AUC và khoảng bất định theo lượt gốc. Nếu 53000–53031 hoàn thành và được dùng thêm để train, phải tạo **một cặp mô hình mới**, khóa trước khi chấm, không trộn vào cặp hiện tại.

Hai file `old.joblib` và `old_plus_wave2_development.joblib` là trọng số của lần so sánh này. Bản `old` tái tạo xác suất validation của MLP Wave 1 đã khóa với sai số tuyệt đối không quá `1e-7`. [Báo cáo máy đọc được](report.json) ghi số lượng và nguồn ZIP.

```bash
PYTHONPATH=. python -m scripts.linh_data_comparison fit --out <new-output-dir>
PYTHONPATH=. python -m scripts.linh_data_comparison predict \
  --models results/ppo-adaptive/hien-v2/wave2/linh-comparison \
  --states <blind-states.csv> --features <blind-features.npz> \
  --out <new-predictions-dir>
```

Lệnh `predict` chỉ đọc state/feature/entropy, từ chối cột nhãn và dữ liệu trùng đã biết; nó xuất xác suất của hai mô hình, điểm `-entropy` và mã băm trong manifest. Không dùng nhãn test để fit hoặc chọn mô hình.

**Giao thức holdout2 khóa sau thí nghiệm này:** mô hình `old_plus_wave2_development.joblib` mới chỉ có 46 trạng thái A11/A33 đã phân tích, chưa gồm lượt thu mới 53000–53031 nên **không phải** mô hình `mlp_cu_moi` cuối cùng. Khi Hiền bàn giao hai thư mục A11/A33 có `states.csv`, `branches.csv`, `features.npz`, chạy `scripts.linh_holdout2 fit --additional <A11> <A33> --out <thư-mục-mới>`. Sau khi Cúc export đầu vào mù, dùng `scripts.linh_holdout2 predict` để xuất đúng định dạng `state_id,split,model,score` và manifest cho Cúc khóa. Script này đã được thử với dữ liệu giả tạo tạm; chưa có kết quả holdout2 thật.
