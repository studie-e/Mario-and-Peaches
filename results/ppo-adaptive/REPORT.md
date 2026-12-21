# Hiền · Đối chứng 4-2

Cập nhật theo dữ liệu đã ghi lúc 2026-12-22T05:53:33+07:00

Từng ô hành động ghi số lượt lấy cờ khi ép nút đúng một quyết định rồi trả quyền cho mạng. Các cột trong một hàng dùng cùng bộ seed tiếp diễn. Chỉ tính bộ đủ bảy hành động. Ở demo và pilot, mỗi trạng thái có tối đa năm lần thử mỗi nút. Số 0 chưa loại trừ khả năng thắng.

## Dữ liệu giao Linh và Cúc

Đã thu 100 lượt gốc theo [giao thức V2](../ppo-validation/PROTOCOL_SUPPLEMENT.md). Nhãn chính là D ≥ 0,5. Pilot và các bản Kaggle chạy lặp test được giữ riêng.

| Tập | Lượt có dữ liệu / đã chạy | Trạng thái | Nhánh đã ghi | Quan trọng | Còn lại |
|---|---:|---:|---:|---:|---:|
| train | 59/60 | 116 | 4060 | 14 | 102 |
| validation | 11/12 | 22 | 1540 | 6 | 16 |
| test | 28/28 | 55 | 3850 | giữ kín | giữ kín |

Xem [dữ liệu và hướng dẫn bàn giao](hien-v2/wave1/README.md). Linh chỉ dùng train để khớp bộ chuẩn hóa, dùng validation để chọn mô hình. Cúc giữ nhãn test đến khi đã nhận dự đoán đóng băng.

## Khi giảm 3,77 điểm, hành động thay đổi từ lúc nào?

Seed 22, màn 4-2, bốn lượt chạy lại từ cùng checkpoint. Trong 60 đợt đầu, hành động và trọng số khớp theo mã băm. Ở đợt 61, cả bốn bản vẫn nhận cùng ảnh và chọn cùng hành động. Chỉ trong đợt này, nhóm giảm phần thưởng tiến xa hơn x = 3.161. Từ đợt 62, tất cả lại dùng chung luật thưởng.

| Phiên bản | Điểm giảm | Lệch gradient L2 | Cosine với B | KL đợt 61 | Đợt đầu khác hành động |
|---|---:|---:|---:|---:|---:|
| Gốc | 0.000 | 0.000000 | 1.000000 | 0.016150 | Không khác |
| Lặp gốc | 0.000 | 0.000000 | 1.000000 | 0.016150 | Không khác |
| Giảm nửa | 1.885 | 0.006096 | 0.999926 | 0.016430 | 62 |
| Bỏ phần vượt trần | 3.770 | 0.012199 | 0.999702 | 0.016196 | 62 |

Hai đối chứng khớp cả 62 đợt. Hai mức giảm đều làm thay đổi lợi thế GAE và trọng số ở đợt 61, rồi làm chuỗi hành động khác ở đợt 62. Bỏ toàn bộ phần vượt trần làm độ lệch gradient của minibatch đầu gần gấp đôi so với giảm nửa, nhưng KL của cả đợt lại nhỏ hơn. Vì vậy chỉ nhìn KL có thể bỏ sót thay đổi trong cách chọn hành động.

3,77 điểm chỉ bằng khoảng 0,265% tổng thưởng thô 1.421,74 ở đợt 61. Kết quả cho biết thời điểm phân kỳ trong một seed. Chưa thể kết luận tỷ lệ thắng về cuối tăng hay giảm. Đã tính lại tích vô hướng và chuẩn từ gradient lưu bằng float64 vì cosine gốc vượt 1 do sai số số học. Xem [kết quả kiểm tra](reward61/audit.json) và [bản gốc](reward61/comparison.json).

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

Đã ghi 840/840 nhánh, có 120 bộ hoàn chỉnh trên 24 trạng thái.

Lấy lần đầu x đạt 1.900 và 2.400 từ B11, C11, C33, B22 với seed 6201–6203. Chỉ lấy mốc thực sự tới được. Giữ riêng B22. Không gộp với demo để tính độ chính xác.

| Trạng thái | Seed | Thả nút | Phải | Phải+A | Phải+B | Phải+A+B | A | Trái | D | R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B11-6201-1 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| B11-6201-2 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| B11-6202-1 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| B11-6202-2 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| B11-6203-1 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 1/5 | 0/5 | 1/5 | 0/5 | 0/5 | 0/5 | 0.200 | 0.200 |
| B11-6203-2 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| B22-6201-1 | 4101, 4102, 4103, 4104, 4105 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0.000 | 0.000 |
| B22-6201-2 | 4101, 4102, 4103, 4104, 4105 | 3/5 | 3/5 | 5/5 | 3/5 | 5/5 | 5/5 | 5/5 | 0.400 | 0.000 |
| B22-6202-1 | 4101, 4102, 4103, 4104, 4105 | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 | 0.000 | 0.000 |
| B22-6202-2 | 4101, 4102, 4103, 4104, 4105 | 4/5 | 4/5 | 5/5 | 4/5 | 5/5 | 5/5 | 5/5 | 0.200 | 0.000 |
| B22-6203-1 | 4101, 4102, 4103, 4104, 4105 | 5/5 | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 1.000 | 0.000 |
| B22-6203-2 | 4101, 4102, 4103, 4104, 4105 | 2/5 | 2/5 | 5/5 | 2/5 | 5/5 | 5/5 | 3/5 | 0.600 | 0.000 |
| C11-6201-1 | 4101, 4102, 4103, 4104, 4105 | 5/5 | 5/5 | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0.200 | 0.019 |
| C11-6201-2 | 4101, 4102, 4103, 4104, 4105 | 1/5 | 1/5 | 4/5 | 1/5 | 4/5 | 4/5 | 1/5 | 0.600 | 0.000 |
| C11-6202-1 | 4101, 4102, 4103, 4104, 4105 | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 0.400 | -0.000 |
| C11-6202-2 | 4101, 4102, 4103, 4104, 4105 | 3/5 | 3/5 | 5/5 | 3/5 | 5/5 | 5/5 | 5/5 | 0.400 | 0.000 |
| C11-6203-1 | 4101, 4102, 4103, 4104, 4105 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0.000 | 0.000 |
| C11-6203-2 | 4101, 4102, 4103, 4104, 4105 | 3/5 | 3/5 | 5/5 | 3/5 | 5/5 | 5/5 | 1/5 | 0.800 | 0.000 |
| C33-6201-1 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 | 0.200 | 0.001 |
| C33-6201-2 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| C33-6202-1 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| C33-6202-2 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| C33-6203-1 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |
| C33-6203-2 | 4101, 4102, 4103, 4104, 4105 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.000 | 0.000 |

D là chênh lệch tỷ lệ thắng cao nhất và thấp nhất. R lấy mức cao nhất trừ trung bình theo xác suất của mạng. Đây là ước lượng thăm dò trên cùng các lần lặp nên có thể lạc quan.

## Đối chứng phần thưởng ở đợt 39

Hai lượt B phải trùng nhau trước khi thử giảm nửa và toàn bộ phần thưởng vượt trần. Chỉ thay đổi đợt 39, so gradient sau cắt chuẩn và KL, không dùng kết quả ngắn để xếp hạng màn.

Lượt B, đã ghi 7 đợt cập nhật.

**Seed 11 chưa tái lập được.** [Kaggle v2](https://www.kaggle.com/code/hiennguyen396/ppo-team10-reward39-20261222) đã dừng ngay đợt đầu. Cả 4.096 hành động khớp với WSL nhưng trọng số sau cập nhật khác nhau. Ở độ chính xác 5 chữ số thập phân, policy loss là −0,01144 trên Kaggle và −0,01143 trên WSL. Chưa thể suy ra tác động ở đợt 39 từ lần chạy này.

**Kiểm chứng riêng với seed 22.** [Phiên Kaggle](https://www.kaggle.com/code/hiennguyen396/ppo-team10-reward61-20261222) dùng lịch sử B22 và C22. Hai bản có 60 đợt đầu trùng thống kê thưởng. C22 bị giữ lại 3,77 điểm ở đợt 61. Kết quả seed 22 được báo riêng vì không thay thế phép tái lập seed 11.

Trạng thái lưu lần cuối `{"stage": "paused_local", "local_last_logged_step": 28672, "remote_kernel": "https://www.kaggle.com/code/hiennguyen396/ppo-team10-reward39-20261222", "remote_version": 2, "remote_stage": "error", "remote_reason": "rollout 1: same action hash, different model hash, policy_loss -0.011439057387178764 vs -0.01143", "independent_replay": "https://www.kaggle.com/code/hiennguyen396/ppo-team10-reward61-20261222", "remote_start_step": 0, "tag": "B", "stop": 40}`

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
