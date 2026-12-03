# Cài đặt và thiết lập huấn luyện

Mario nhận bảy hành động trong tập `simple`. Mỗi quyết định được lặp tối đa bốn khung hình. `FrameSkip` cộng phần thưởng qua các khung đã chạy và lấy giá trị lớn nhất tại mỗi điểm ảnh của hai khung cuối để giảm nhấp nháy của sprite. `GrayResize` đổi ảnh RGB thành ảnh xám 84 × 84. Mạng nhận bốn ảnh liên tiếp, nhờ đó có thể suy ra hướng di chuyển. `ScalarizeReward` lấy tích vô hướng của véc-tơ phần thưởng với bộ trọng số `(1, 1, 2, 0.05, 0.05)` theo thứ tự tiến độ, thời gian, chết, xu và địch.

Nhóm đã chạy qua 39/39 bài kiểm tra trên mã dùng để so sánh bốn checkpoint 1-4. Trong đó, kiểm tra đầu cuối dùng trình giả lập thật để xác minh hình dạng quan sát, chạy một vòng huấn luyện nhỏ và đọc lại checkpoint để đánh giá. Mã và kết quả của phép so sánh được ghi trong `results/so-sanh-1-4-bon-nguoi-100-luot-20261204/`.

| Màn | Nguồn trọng số | Seed train | Ngân sách và checkpoint |
|---|---|---:|---|
| 1-1 | PPO của Cúc | 1 | Chọn checkpoint 3.002.368 bước |
| 1-4 | Trọng số 1-1, Chi bổ sung phần thưởng khi train | 2 | Chọn checkpoint 3.002.368 bước |
| 4-2 | Trọng số 1-1 của Cúc, đưa bộ đếm bước về 0 và dùng optimizer mới | 1 | Ngân sách đầu tiên 1 triệu bước |

Cả ba cấu hình dùng CPU, γ = 0,99, 16 môi trường và 2 luồng Torch. Mỗi lần cập nhật thu 256 bước ở mỗi môi trường, tổng cộng 4.096 mẫu. Một mốc ngân sách có thể nằm giữa hai lần cập nhật. Ví dụ, mốc 3 triệu ứng với checkpoint thực tế ở bước 3.002.368.

Để chọn bản 1-4, nhóm chấm mỗi checkpoint 100 lượt cùng seed 2026. Chi và Linh cùng thắng 100 lượt, Hiền và Cúc cùng thắng 98 lượt. Nhóm chọn Chi vì đạt cùng số lượt thắng với ít bước train hơn Linh (9.506.816 bước). Khi chấm theo đề, nhóm dùng 20 lượt seed 2026 và lưu JSON cùng video. Môi trường đánh giá tắt định hình phần thưởng và chuẩn hóa phần thưởng.
