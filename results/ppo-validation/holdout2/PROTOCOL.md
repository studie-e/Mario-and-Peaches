# Tập giữ riêng 2 · Giao thức chấm predictor dữ liệu cũ và cũ + mới

**Cúc · 22/12/2026 · dành cho Hiền, Linh, Chi.** Bản máy đọc là [protocol.json](protocol.json), bảng lượt là [episodes.csv](episodes.csv). Cả hai đã khóa trước khi thu bất kỳ lượt nào dưới đây. Mã [holdout2.py](../../../scripts/ppo_validation/holdout2.py) từ chối chạy nếu hai tệp này khác mã.

**Câu hỏi.** Linh thêm dữ liệu A11/A33 của Hiền vào train thì PR-AUC của MLP tăng hay giảm? Cả hai mô hình chấm trên cùng một tập trạng thái mà chưa ai xem nhãn.

## 1. Vì sao cần tập mới

- Test Wave 1 (seed 70000–70027) đã mở lúc 15:20 ngày 22/12. MLP đạt 0,29, entropy thấp đạt 0,38, chỉ có 6/55 mẫu dương. Tập này không còn mù.
- A11/A33 Wave 2 (seed 52000–52023) đã có nhãn và nay là dữ liệu train mới.
- Hiền đề xuất giữ riêng A22. Nhưng A22 thắng 0/60 nên nhiều khả năng gần như không có mẫu dương, mà PR-AUC cần mẫu dương. Một checkpoint cũng không tách được phần dữ liệu mới giúp ở đâu. Giao thức này giữ A22 và dải seed Hiền đề xuất, rồi thêm bảy checkpoint khác.

## 2. Dữ liệu giữ riêng

| Nhóm | Checkpoint (bước 1.003.520) | Cờ /60 cũ | Mô hình nào đã gặp | Lượt gốc |
|---|---|---:|---|---:|
| cũ | B11, C11, C33 | 1, 58, 0 | cả hai | 6 mỗi bản |
| thêm mới | A11, A33 | 42, 48 | chỉ `mlp_cu_moi` | 6 mỗi bản |
| chưa train | A22, B33, C22 | 0, 40, 54 | không bản nào | 6 mỗi bản |

- **Lượt gốc.** 48 lượt, prefix_seed 54000–54047. Lượt thứ i dùng checkpoint thứ (i mod 8) theo thứ tự B11, C11, C33, A11, A33, A22, B33, C22. Đơn vị độc lập là cả lượt gốc.
- **Trạng thái.** Mỗi lượt có hai mốc x rút trước bằng `default_rng([prefix_seed, 2])`, một trong [400, 1700) và một trong [1700, 2900). Trạng thái là bước đầu tiên có x ≥ mốc. Lượt không tới mốc ghi `not_reached`, không rút lại, không thay lượt. Số NOOP và cách lấy giống Wave 1.
- **Nhánh.** Đủ 7 hành động × seed tiếp diễn 4801–4810 cho mọi trạng thái đạt, bất kể kết quả. Tối đa 96 trạng thái, 6.720 nhánh. Trạng thái thiếu bộ đủ bảy hành động không được chấm và được ghi số lượng.
- **Ảnh trùng.** Trạng thái có `obs_hash` trùng bất kỳ dữ liệu nào khác của nhóm bị loại trước khi mở nhãn. Phần so sánh gồm Wave 1, Wave 2, dữ liệu bổ sung, pilot và demo.

**Phần cấm dùng để train, chọn mô hình, chọn ngưỡng hay dừng sớm, với cả hai mô hình:**

- prefix_seed 54000–54999 và seed tiếp diễn 4801–4899;
- mọi trạng thái của A22, B33, C22, kể cả 14 trạng thái B33 trong test Wave 1;
- test Wave 1 (70000–70027). Như vậy hiệu giữa hai mô hình chỉ đến từ dữ liệu A11/A33.

**Kế hoạch train bổ sung của Hiền được chấp nhận nguyên trạng:** A11 dùng seed 53000–53015, A33 dùng 53016–53031, seed tiếp diễn 4701–4710. Hai dải này không chạm tập giữ riêng.

## 3. Nhãn

- **Nhãn chính:** D ≥ 0,5, tức nút tốt nhất thắng hơn nút kém nhất ít nhất 5/10 seed. Giữ nguyên Wave 1.
- **Nhãn phụ:** D_cv ≥ 0,5, báo cạnh nhãn chính. D thiên cao khi ít lần lặp. Trường hợp xấu nhất là bảy nút thật sự như nhau: với 10 seed, khoảng 29% trạng thái vẫn bị gắn nhãn dương theo D, và khoảng 8% theo D_cv.

## 4. Linh giao gì

| Mô hình | Dữ liệu train | Bắt buộc |
|---|---|---|
| `mlp_cu` | Wave 1 train, 116 trạng thái. Validation Wave 1 chỉ để chọn hoặc dừng sớm, như bản V2 | Có |
| `mlp_cu_moi` | Như trên, thêm 46 trạng thái A11/A33 Wave 2 và dữ liệu bổ sung A11/A33 của Hiền | Có |
| `mlp_v2`, `mlp_cu_r2`, `mlp_cu_moi_r2`… | Bản MLP đã khóa (SHA-256 `15eec777…`) hoặc các seed train khác | Không |

- Hai mô hình bắt buộc dùng cùng kiến trúc, cùng đầu vào 512 chiều, cùng siêu tham số, seed train và quy tắc dừng. Mỗi điều kiện fit bộ chuẩn hóa trên train của chính nó. Không chọn lại kiến trúc bằng tập này.
- `predictions.csv` có cột `state_id,split,model,score`, với `split = holdout2`. Mỗi mô hình phải dự đoán đủ mọi trạng thái trong `states.csv` Cúc export. Điểm cao nghĩa là quan trọng hơn.
- `manifest.json` có dạng `{"models": {"mlp_cu": {"sha256": "...", "train_states": [...], "selection_states": [...]}, ...}}`. Mã từ chối khóa nếu `train_states` hoặc `selection_states` chạm phần cấm ở mục 2. Mã cũng từ chối nếu `mlp_cu_moi` thiếu trạng thái train nào của `mlp_cu`.
- Cúc tự tính hai đối chứng từ `states.csv`: **entropy thấp** (điểm = −H của mạng đang điều khiển) và entropy cao.

## 5. Cách chấm

| Mục | Quy định |
|---|---|
| Chỉ số chính | PR-AUC dạng average precision. Các điểm bằng nhau tính chung một ngưỡng, như `evaluate_predictions` |
| Báo kèm | Tỷ lệ mẫu dương, cũng là PR-AUC kỳ vọng của điểm hằng |
| Khoảng bất định | Bootstrap theo lượt gốc, rút lại trong từng checkpoint, 10.000 lần, seed 0, phân vị 2,5–97,5. Hiệu hai mô hình tính trên cùng mẫu bootstrap. Báo tỷ lệ mẫu bootstrap bị bỏ vì không có mẫu dương |
| So sánh chính | PR-AUC(`mlp_cu_moi`) − PR-AUC(`mlp_cu`), nhãn D, cả 48 lượt |
| So sánh phụ | Cùng hiệu đó trong từng nhóm cũ, thêm mới, chưa train. Từng MLP trừ entropy thấp. Các hiệu trên với nhãn D_cv |
| Đủ để kết luận | Ít nhất 5 trạng thái dương, 5 âm, 10 lượt gốc, và không quá 5% mẫu bootstrap bị bỏ. Không đủ thì ghi "thiếu dữ liệu" |
| Kết luận | Khoảng 95% nằm hẳn trên 0: **tăng**. Hẳn dưới 0: **giảm**. Chứa 0: **chưa phân biệt được** |

Vì rút lại trong từng checkpoint, khoảng này áp dụng cho đúng 8 checkpoint trên. Khi tính lại validation Wave 1, PR-AUC trùng số của Linh (MLP 0,5748, entropy thấp 0,4174). Khoảng của MLP là 0,455–0,877, hẹp hơn mức 0,308–0,950 của bootstrap không phân tầng.

Sau khi mở nhãn không thêm lượt, không đổi nhãn, nhóm hay ngưỡng. Bảng nào không đủ dữ liệu thì vẫn báo nguyên trạng.

## 6. Thứ tự làm việc và lệnh

1. **Cúc** khóa giao thức (đã làm, commit cùng file này).
2. **Hiền** thu tập giữ riêng trên Kaggle, mỗi checkpoint một notebook `holdout2_branches_<checkpoint>`, chạy song song, ước tính 1,5–3 giờ mỗi notebook. Giao Cúc cả thư mục `holdout2/<checkpoint>/` và **không mở `branches.csv`**. Dữ liệu bổ sung A11/A33 chạy riêng bằng `scripts.hien_expand_data`.
3. **Cúc** export `states.csv` (đã bỏ cột `control_*`) và `features.npz` cho Linh.
4. **Linh** train hai điều kiện, dự đoán, giao `predictions.csv` và `manifest.json`. **Chi** kiểm tải mô hình nếu cần.
5. **Cúc** chạy `lock-predictions` và commit `predictions_lock.json` **trước** khi mở nhãn.
6. **Cúc** chạy `score` đúng một lần. Bảng công khai ghi vào `RESULTS.md`, `scores.csv`, `contrasts.csv`, `counts.csv` trong thư mục này. Nhãn từng trạng thái nằm trong `holdout2-PRIVATE/`, không đưa lên Git.

```bash
python -m scripts.ppo_validation.holdout2 collect --checkpoint A22          # Linux/WSL; trên Kaggle dùng notebook
python -m scripts.ppo_validation.holdout2 export --data results/ppo-validation/holdout2-PRIVATE/* --out <thư mục giao Linh>
python -m scripts.ppo_validation.holdout2 lock-predictions --predictions predictions.csv --manifest manifest.json \
    --exported <thư mục giao Linh>/states.csv
python -m scripts.ppo_validation.holdout2 score --data results/ppo-validation/holdout2-PRIVATE/* \
    --known results <thư mục dữ liệu bổ sung của Hiền> \
    --predictions predictions.csv --manifest manifest.json
```

## 7. Giới hạn biết trước

- Theo tỷ lệ dương cũ (C11 14/39, A11 8/22, A33 5/24, B33 3/14, B11 và C33 0/77), tập này dự kiến có khoảng 15–20 mẫu dương. Khoảng bất định của hiệu PR-AUC có thể vẫn rộng cỡ ±0,2. Kết quả "chưa phân biệt được" là kết quả hợp lệ.
- Nhóm chưa train có thể không đủ 5 mẫu dương nếu A22 và C22 ít trạng thái quan trọng.
- Dữ liệu mới chỉ thuộc họ A. Nếu `mlp_cu_moi` tốt hơn ở nhóm thêm mới mà không tốt hơn ở nhóm chưa train, đó là bằng chứng thêm độ phủ checkpoint, chưa phải bằng chứng mô hình khái quát tốt hơn.
- Một seed train cho mỗi điều kiện không tách được nhiễu do train và tác động của dữ liệu. Nếu Linh giao thêm seed train, các bản đó được báo cạnh bảng chính.

## 8. Bảng sẽ điền sau khi mở nhãn

| Nhóm | Trạng thái / lượt | Tỷ lệ dương | `mlp_cu` | `mlp_cu_moi` | Entropy thấp | Hiệu mới − cũ [95%] | Kết luận |
|---|---:|---:|---:|---:|---:|---:|---|
| Tất cả | | | | | | | |
| Cũ | | | | | | | |
| Thêm mới | | | | | | | |
| Chưa train | | | | | | | |
