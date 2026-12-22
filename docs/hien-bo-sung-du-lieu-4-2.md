# Hiền · Đề xuất thu thêm dữ liệu màn 4-2

**Trạng thái ngày 22/12.** Hai cấu hình train đã qua kiểm tra mốc và mã băm trong WSL. Cúc cần xác nhận cách chia checkpoint và seed trước khi thu chính thức.

| Mục đích | Checkpoint ở bước 1.003.520 | Seed lượt gốc | Seed tiếp diễn |
|---|---|---|---|
| Bổ sung train | A11 | 53000–53015 | 4701–4710 |
| Bổ sung train | A33 | 53016–53031 | 4701–4710 |
| Đề xuất Cúc giữ riêng | A22 | 54000–54023 | 4801–4810 |

Chọn A11 và A33 vì đã tìm thấy ví dụ dương ở cả hai checkpoint. A22 cùng họ A nhưng khác seed train. Cúc cần đối chiếu checkpoint này với dữ liệu dùng để fit/chọn predictor trước khi khóa. Phép thử trên A22 đo mức khái quát trong họ A.

Mỗi lượt rút hai mốc x từ [400, 1700) và [1700, 2900), giữ toàn bộ mốc theo kế hoạch kể cả khi Mario không tới. Mỗi mốc đạt có 7 hành động và 10 seed dùng chung giữa các hành động. Tổng train tối đa 64 trạng thái và 4.480 nhánh. Khi ghép với Wave 1 và dữ liệu phát triển Wave 2, đối chiếu state_id, lượt gốc và mã băm ảnh giữa các tập trước khi fit. Cúc loại ảnh test trùng dữ liệu phát triển trước khi mở nhãn. Báo số lượt và số trạng thái còn lại theo checkpoint.

Linh có thể thử ghép gói A11/A33 từ Wave 2 ngay bằng state_id. Hai bảng metrics có 46 dòng và 13 nhãn dương; đặc trưng đầu vào ở features.npz. Nếu đưa 46 trạng thái này vào train, ghi rõ trong cấu hình thí nghiệm. Giữ nguyên nhãn D ≥ 0,5, encoder, thuật toán và cách chọn mô hình khi so dữ liệu cũ với dữ liệu mở rộng.

Chạy từ gốc repo trên Linux với checkpoint và encoder đã ghim. Bỏ tùy chọn cuối để chỉ kiểm tra kế hoạch.

Sau khi Cúc chốt tập đánh giá độc lập, người giữ dữ liệu xuất đầu vào mù bằng `python -m scripts.hien_blind_features <thu-muc-goc> <thu-muc-moi>`. Chỉ giao Linh hai tệp trong thư mục mới. Script giữ các mốc đã tới, loại ảnh trùng bộ phát triển hoặc test cũ và ghép vector theo state_id. Cúc chấm trên các ID được giữ. Nếu bổ sung dữ liệu train sau khi khóa cặp mô hình, cần kiểm lại trùng ảnh trên toàn bộ tập mở rộng và khóa cặp mới trước khi chấm.

[Bộ ghép có sẵn cho Linh](../results/ppo-adaptive/hien-v2/expanded-development) đã qua hàm nạp chính thức với 162 mẫu train và 22 mẫu validation. Để tạo hai gói Kaggle độc lập cho A11/A33, chạy `python -m scripts.package_hien_expansion`. Mỗi gói trong `tmp/pdfs/expanded-train-kaggle` có run.py và kernel-metadata.json, dùng dataset riêng Wave 2 của Hiền. Chỉ gửi hai gói lên hàng đợi khi Cúc khóa cách chia tập thu mới.

```bash
python -m scripts.hien_expand_data A11 --out outputs/expanded-training --collect
python -m scripts.hien_expand_data A33 --out outputs/expanded-training --collect
```
