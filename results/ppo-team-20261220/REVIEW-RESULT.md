# Biên bản kiểm tra PPO ngày 21/12/2026

Giờ Việt Nam. Theo [10 tiêu chí nội bộ](REVIEW.md), điểm tự kiểm cuối là **10/10**. Điểm này đánh giá việc thực hiện và lưu bằng chứng. Tỷ lệ qua màn nằm trong [kết quả từng seed](RESULTS.md).

## Vòng 1 · 16 giờ 37 đến 16 giờ 45

Hàng đợi hoàn thành lúc 16 giờ 37. Máy train chạy `python -m pytest -q tests` (58 test đạt trong 41,82 giây) và `python -m scripts.ppo_review --replay` (mã thoát 0). Đủ bằng chứng cho mục 1–6, tạm tính 6/10. Bốn mục phân tích và công bố còn chờ đối chiếu.

## Vòng 2 · 16 giờ 52 đến 16 giờ 59

Kiểm lại các cặp và dữ liệu demo. Phát hiện README vẫn mô tả hàng đợi đang chạy, dẫn tới tệp trạng thái cục bộ. Lệnh kiểm tra đầy đủ cần mã đóng băng, trọng số tạm và checkpoint giữa chừng mà bản Git không lưu. Đã sửa hướng dẫn, thêm chế độ riêng `--published` và test kiểm tra xuống dòng. Bản kiểm đầy đủ vẫn yêu cầu cả hai mốc. Không sửa mô hình, phân nhóm, thuật toán chấm hoặc JSON đánh giá.

Xuất mã, test, cấu hình, nguồn 1-4 và hai thư mục kết quả từ Git index sang thư mục trống. Chạy `python -m scripts.ppo_review --published` thành công, sau đó `python -m pytest -q tests` đạt 59/59 trong 46,45 giây.

| Mục | Điểm | Bằng chứng đã đối chiếu |
|---|---:|---|
| 1. Giao thức | 1 | [17 cấu hình](protocol.json), hash mã và ảnh khớp. Trọng số khởi tạo 4-2 bằng từng tensor nguồn 1-4, Adam rỗng, bước 0. |
| 2. Huấn luyện | 1 | 17 × 245 rollout. Máy train đọc đủ 34 checkpoint ở 503.808 và 1.003.520 bước, tensor hữu hạn. SHA-256 của 17 bản cuối khớp cả trên bản xuất Git. |
| 3. Log | 1 | Đối chiếu NOOP từng môi trường, số thứ tự lượt, tổng độ dài, cờ, cắt kẹt, thành phần thưởng và bước warp của lượt dở. |
| 4. Chấm | 1 | 51 JSON hợp lệ, 1.020 lượt trên seed 2026, 123 và 731, 20 lượt mỗi seed. Đã kiểm dãy NOOP, bước, x trung bình và ngưỡng 16/20. |
| 5. Phát lại | 1 | Khớp NOOP, độ dài và x cuối của 55 lượt seed 2026. Hai bộ đủ 20 lượt khớp cả số cờ, A11 đạt 14 và 1-1 g90/n90 seed 11 đạt 17. 15 bản còn lại kiểm lượt đầu. |
| 6. Hồi quy | 1 | 58 test ban đầu và một test mới đều đạt. Test mới chấp nhận đổi CRLF/LF ở mã và YAML, bác bỏ nội dung khác hoặc đổi byte nhị phân. |
| 7. Thưởng 4-2 | 1 | Tính lại [sáu cặp](paired.csv) từ bảng gốc, kiểm lần thắng đầu, cắt kẹt, tới mốc rẽ và x cuối. B−A thay đổi −41, +56, −8 cờ. C−B thay đổi +57, −2, −40 cờ. C33 kết thúc trong dải warp 59/60 lượt dù đã chặn thưởng thêm. |
| 8. Hai γ | 1 | Đối chiếu [tám cặp](gamma-pairs.csv), AUC, mốc 0,8 và độ lệch chuẩn thưởng. Tăng γ chuẩn hóa làm đổi chiều tác động lên số cờ tùy γ GAE. Cặp 0,90/0,90 dẫn đầu trên cả hai seed train. |
| 9. Demo | 1 | Giải mã 2.040 và 1.686 khung hình, xem ảnh hai mốc và cuối lượt. Kiểm logic nút mốc và A/B/C bằng JavaScript, đối chiếu sáu tổng và G qua wrapper. Đo lại [54 dòng](actions-all.csv) trên ảnh khóa. Đã xem ba biểu đồ. |
| 10. Công bố | 1 | [Kết luận](README.md) ghi rõ hai quỹ đạo cố định, ảnh chọn từ lượt Chi, khác biệt giữa máy và số seed train ít. Đã rà tệp Git, liên kết, xung đột, khóa truy cập và chạy lại từ bản xuất. Log máy, trạng thái điều phối và checkpoint giữa chừng chỉ lưu cục bộ. |

**Phạm vi kiểm tra** gồm đối chiếu toàn bộ 1.020 lượt đã ghi và tái chạy mẫu 55 lượt. Phần demo kiểm dữ liệu và điều khiển bằng mã, chưa kiểm tốc độ phát đồng bộ trên từng trình duyệt. Giữ nguyên các mô hình đạt 0/60 để người đọc kiểm tra phản ví dụ.
