# Hiền · Đối chứng 4-2

Cập nhật theo dữ liệu đã ghi lúc 2026-12-22T00:41:19+07:00

Từng ô hành động ghi số lượt lấy cờ khi ép nút đúng một quyết định rồi trả quyền cho mạng. Các cột trong một hàng dùng cùng bộ seed tiếp diễn. Chỉ tính bộ đủ bảy hành động. Mỗi trạng thái chỉ có tối đa năm lần thử mỗi nút. Số 0 chưa loại trừ khả năng thắng.

## Ba tình huống đã biết

Đã ghi 105/105 nhánh, có 15 bộ hoàn chỉnh trên 3 trạng thái.

B11-01 ở bước 189, Chi-02 ở 248 và Chi-21 ở 242. Ba lượt gốc đã được phát lại độc lập. Thắng sau khi đổi nút trong một lượt cũ không bảo đảm thắng khi đổi chuỗi lấy mẫu phía sau.

| Trạng thái | Seed | Thả nút | Phải | Phải+A | Phải+B | Phải+A+B | A | Trái | D | R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B11-01 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 1/5 | 0/5 | 1/5 | 0/5 | 0/5 | 1/5 | 0.200 | 0.200 |
| Chi-02 | 4101, 4102, 4103, 4104, 4105 | 1/5 | 1/5 | 0/5 | 1/5 | 0/5 | 0/5 | 0/5 | 0.200 | 0.200 |
| Chi-21 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 1/5 | 0/5 | 1/5 | 1/5 | 0/5 | 0.200 | 0.186 |

D là chênh lệch tỷ lệ thắng cao nhất và thấp nhất. R lấy mức cao nhất trừ trung bình theo xác suất của mạng. Đây là ước lượng thăm dò trên cùng các lần lặp nên có thể lạc quan.

## Mẫu thăm dò trên các lượt mới

Đã ghi 336/840 nhánh, có 48 bộ hoàn chỉnh trên 24 trạng thái.

Lấy lần đầu x đạt 1.900 và 2.400 từ B11, C11, C33, B22 với seed 6201–6203. Chỉ lấy mốc thực sự tới được. Giữ riêng B22. Không gộp với demo để tính độ chính xác.

| Trạng thái | Seed | Thả nút | Phải | Phải+A | Phải+B | Phải+A+B | A | Trái | D | R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B11-6201-1 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| B11-6201-2 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| B11-6202-1 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| B11-6202-2 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| B11-6203-1 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| B11-6203-2 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| B22-6201-1 | 4101, 4102 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.000 | 0.000 |
| B22-6201-2 | 4101, 4102 | 1/2 | 1/2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | 0.500 | 0.000 |
| B22-6202-1 | 4101, 4102 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.000 | 0.000 |
| B22-6202-2 | 4101, 4102 | 1/2 | 1/2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | 0.500 | 0.000 |
| B22-6203-1 | 4101, 4102 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1.000 | 0.000 |
| B22-6203-2 | 4101, 4102 | 0/2 | 0/2 | 2/2 | 0/2 | 2/2 | 2/2 | 1/2 | 1.000 | 0.000 |
| C11-6201-1 | 4101, 4102 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.000 | -0.000 |
| C11-6201-2 | 4101, 4102 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 | 0.000 | 0.000 |
| C11-6202-1 | 4101, 4102 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.000 | -0.000 |
| C11-6202-2 | 4101, 4102 | 0/2 | 0/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 1.000 | 0.000 |
| C11-6203-1 | 4101, 4102 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.000 | 0.000 |
| C11-6203-2 | 4101, 4102 | 1/2 | 1/2 | 2/2 | 1/2 | 2/2 | 2/2 | 0/2 | 1.000 | 0.000 |
| C33-6201-1 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| C33-6201-2 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| C33-6202-1 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| C33-6202-2 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| C33-6203-1 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |
| C33-6203-2 | 4101, 4102 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0.000 | 0.000 |

D là chênh lệch tỷ lệ thắng cao nhất và thấp nhất. R lấy mức cao nhất trừ trung bình theo xác suất của mạng. Đây là ước lượng thăm dò trên cùng các lần lặp nên có thể lạc quan.

## Đối chứng phần thưởng ở đợt 39

Hai lượt B phải trùng nhau trước khi thử giảm nửa và toàn bộ phần thưởng vượt trần. Chỉ thay đổi đợt 39, so gradient sau cắt chuẩn và KL, không dùng kết quả ngắn để xếp hạng màn.

Lượt B, đã ghi 7 đợt cập nhật.

Trạng thái lưu lần cuối `{"stage": "paused_local", "local_last_logged_step": 28672, "remote_kernel": "https://www.kaggle.com/code/hiennguyen396/ppo-team10-reward39-20261222", "remote_version": 1, "remote_start_step": 0, "tag": "B", "stop": 40}`

## Thử nghiệm bộ điều khiển entropy

UCB, β cố định, β ngẫu nhiên và PBT bốn thành viên dùng C11 tại 503.808 bước. Mỗi đoạn đặt lại giả lập và chuẩn hóa, kế thừa Adam. Chỉ thử vận hành, validation ngắn và chi phí PBT cao hơn. Không phải điểm chấm chính thức.

Đã ghi 28 lượt kiểm tra cấu hình.

| Vòng | Phương pháp | β | Tỷ lệ cờ validation |
|---:|---|---:|---:|
| 1 | fixed | 0.01 | 1.0 |
| 1 | random | 0.01 | 1.0 |
| 1 | ucb | 0.003 | 1.0 |
| 1 | pbt-0 | 0.003 | 1.0 |
| 1 | pbt-1 | 0.01 | 1.0 |
| 1 | pbt-2 | 0.02 | 1.0 |
| 1 | pbt-3 | 0.03 | 1.0 |
| 2 | fixed | 0.01 | 1.0 |
| 2 | random | 0.03 | 1.0 |
| 2 | ucb | 0.01 | 1.0 |
| 2 | pbt-0 | 0.003 | 1.0 |
| 2 | pbt-1 | 0.01 | 1.0 |
| 2 | pbt-2 | 0.02 | 1.0 |
| 2 | pbt-3 | 0.03 | 1.0 |
| 3 | fixed | 0.01 | 1.0 |
| 3 | random | 0.01 | 1.0 |
| 3 | ucb | 0.03 | 1.0 |
| 3 | pbt-0 | 0.003 | 1.0 |
| 3 | pbt-1 | 0.01 | 1.0 |
| 3 | pbt-2 | 0.02 | 1.0 |
| 3 | pbt-3 | 0.03 | 1.0 |
| 4 | fixed | 0.01 | 1.0 |
| 4 | random | 0.01 | 1.0 |
| 4 | ucb | 0.003 | 1.0 |
| 4 | pbt-0 | 0.003 | 1.0 |
| 4 | pbt-1 | 0.01 | 1.0 |
| 4 | pbt-2 | 0.02 | 1.0 |
| 4 | pbt-3 | 0.03 | 1.0 |

Trạng thái lưu lần cuối `{"stage": "complete", "total_train": 3584, "total_validation": 11774, "ucb_counts": [2, 1, 1], "ucb_gains": [0.0, 0.0, 0.0]}`

Thời điểm cập nhật phản ánh lần đọc tệp. Nếu máy hoặc WSL dừng, trạng thái đã lưu có thể cũ. Dữ liệu thô nằm trong thư mục con. Các gói ZIP chỉ đưa vào phần đã chạy xong, không chứa trọng số.
