# Kết quả thăm dò Wave 2

## 4-2 sau 8.192 bước bổ sung

Đã kiểm tra đủ ba cấu hình ở 3/3 seed train. Mỗi ô là số lượt lấy cờ trên 20 lượt validation. Chênh lệch tính theo điểm phần trăm.

| Seed | β cố định | β(s) | β xáo | So với cố định | So với xáo |
|---|---:|---:|---:|---:|---:|
| 711 | 7 | 5 | 6 | -10 | -5 |
| 712 | 8 | 7 | 7 | -5 | +0 |
| 713 | 12 | 7 | 4 | -25 | +15 |

| Nhánh | Tỷ lệ cờ trung bình | Độ lệch chuẩn giữa seed | β trung bình | Bước train | Bước validation |
|---|---:|---:|---:|---:|---:|
| Cố định | 45.0% | 13.2% | 0.010000 | 24576 | 23763 |
| Thích ứng | 31.7% | 5.8% | 0.006875 | 24576 | 27694 |
| Xáo | 28.3% | 7.6% | 0.006895 | 24576 | 24545 |

Đã đối chiếu quan sát và hành động ở đợt đầu, phân bố β của hai nhánh có dự đoán và thứ tự NOOP khi chấm. Ngân sách train và số lượt validation bằng nhau. Chi phí validation tính cả NOOP, thay đổi theo thời lượng mỗi lượt. Một lượt validation dùng lại seed 8102 không phải một seed train mới.

- So với β cố định, β(s) hơn ở 0/3 seed, bằng ở 0/3, kém ở 3/3. Chênh lệch trung bình -13.3 điểm phần trăm.
- So với β xáo, β(s) hơn ở 1/3 seed, bằng ở 1/3, kém ở 1/3. Chênh lệch trung bình +3.3 điểm phần trăm.

Ba seed và một checkpoint xuất phát chỉ cho bằng chứng thăm dò. Chưa dùng seed chấm cuối, không dùng bảng này để thay checkpoint nộp.

## Kiểm tra độ nhạy với cách lấy mẫu

Giữ lại 9 checkpoint và chuỗi NOOP. Đặt lại seed Torch bằng seed môi trường ở đầu từng lượt. Đây là phép kiểm tra bổ sung sau khi xem kết quả, tách khỏi bộ chấm gốc.

| Seed train | β cố định | β(s) | β xáo |
|---|---:|---:|---:|
| 711 | 5/20 | 9/20 | 5/20 |
| 712 | 7/20 | 9/20 | 8/20 |
| 713 | 9/20 | 10/20 | 10/20 |
| Tổng | 21/60 | 28/60 | 23/60 |

Thêm 72257 bước validation tính cả NOOP. Không train thêm và không gộp hai cách chấm.

## A11 chưa gặp khi huấn luyện predictor

Có 8/22 trạng thái quan trọng, từ 12 lượt có dữ liệu.

AP của MLP là 0.369, điểm hằng 0.364, entropy cao 0.284, entropy thấp 0.610. Khoảng bootstrap 95% cho AP của MLP theo lượt gốc là 0.218–0.549.

Chênh lệch AP trên cùng mẫu bootstrap theo lượt gốc, với khoảng 95% trong ngoặc.

- MLP so với điểm hằng đạt +0.005 (-0.096 đến +0.237).
- MLP so với entropy thấp đạt -0.240 (-0.569 đến +0.131).

## A33 chưa gặp khi huấn luyện predictor

Có 5/24 trạng thái quan trọng, từ 12 lượt có dữ liệu.

AP của MLP là 0.377, điểm hằng 0.208, entropy cao 0.189, entropy thấp 0.495. Khoảng bootstrap 95% cho AP của MLP theo lượt gốc là 0.156–1.000.

Chênh lệch AP trên cùng mẫu bootstrap theo lượt gốc, với khoảng 95% trong ngoặc.

- MLP so với điểm hằng đạt +0.169 (-0.008 đến +0.792).
- MLP so với entropy thấp đạt -0.118 (-0.610 đến +0.696).
