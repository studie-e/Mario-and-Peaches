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

## Kết quả các màn Hiền đã train đến ngày 09/12/2026

**2-4 đạt 20/20 và 98/100 ở mốc 3M**, sau khi đạt 18/20 (88/100) ở mốc 1M; đây là màn ngoài danh sách cao nhất Hiền đã thử. Cả bốn lượt train dùng seed 1. Mỗi checkpoint được chấm bằng seed đánh giá 2026, ngưỡng vượt màn là 16/20.

| Màn ngoài danh sách | Model xuất phát | Thắng ở 503.808 bước | Thắng ở 1.003.520 bước | X trung bình ở 1.003.520 bước |
|---|---|---:|---:|---:|
| [2-4](../runs/2-4/hien-transfer-seed1-1m/step_001003520_20.json) | 1-4 của Chi | 8/20 | **18/20** | 2.060,40 |
| [7-1](../runs/7-1/hien-transfer-seed1-1m/step_001003520_20.json) | 1-1 của Cúc | 1/20 | 4/20 | 1.997,45 |
| [4-2](../runs/4-2/hien-transfer-seed1-1m/step_001003520_20.json) | 1-1 của Cúc | 0/20 | 1/20 | 2.608,15 |
| [8-1](../runs/8-1/hien-transfer-seed1-1m/step_001003520_20.json) | 1-4 của Chi | 0/20 | 0/20 | 2.300,90 |

Checkpoint 2-4 đạt ngưỡng kỹ thuật. Việc giảng viên chấp nhận 2-4 cho phần điểm thưởng vẫn là câu hỏi mở trong [kế hoạch nhóm](../ke-hoach-mario-ppo.md).

Sau mốc 1M, Hiền huấn luyện tiếp 2-4 lên 3M (dừng ở bước 3.002.368): **20/20** và **98/100**, `mean_x_pos = 2256,65` ở 20 lượt và `2237,74` ở 100 lượt. Checkpoint là `best_models/2-4/checkpoint_3m.pt`, kèm `evaluation_20.json` và `evaluation_100.json`; lịch sử nằm trong `runs/2-4/hien-resume-seed1-3m-part2/`.

| Màn | Lượt train của Hiền | Bước | Thắng / 20 | Thắng / 100 |
|---|---|---:|---:|---:|
| 1-1 | Benchmark CPU | 53.248 | 0/20 | — |
| 1-1 | γ = 0,9, seed 1 | 3.002.368 | 19/20 | — |
| 1-2 | Thăm dò ban đầu | 1.003.520 | 1/20 | — |
| 1-2 | Chuyển giao từ Cúc, cấu hình cơ sở | 1.003.520 | 0/20 | — |
| 1-2 | Chuyển giao từ Cúc, hệ số entropy 0,03 | 1.003.520 | 0/20 | 5/100 |
| 1-4 | Thăm dò ban đầu | 1.003.520 | 18/20 | — |
| 1-4 | Chuyển giao từ Cúc | 1.003.520 | 17/20 | 94/100 |
| 1-4 | Tiếp tục từ bản 1M nguồn Cúc | 5.001.216 | — | **98/100** |
| 2-4 | Tiếp tục từ bản 1M lên 3M | 3.002.368 | **20/20** | **98/100** |

Cả hai cột dùng seed đánh giá 2026. Dấu “—” nghĩa là chưa có số liệu cho giao thức đó trong bảng tổng hợp. Xem [kết quả 1-1 của Hiền](../results/so-sanh-1-1-20261126/hien.json), [chi tiết các biến thể 1-2](ket-luan-hien-1-2-20261129.md) và [so sánh hai checkpoint 1-4 của Hiền](../runs/1-4/hien-cuc-selected-5m-20261130/comparison_1m_vs_5m.json).
