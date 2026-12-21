# Kiểm định trước khi đưa kết quả PPO lên main

Tự chấm chất lượng công việc theo 10 tiêu chí, mỗi tiêu chí có đủ bằng chứng được 1 điểm. Đây là thang nội bộ của nhóm. Tỷ lệ thắng thấp vẫn là dữ liệu có giá trị nếu thí nghiệm được thực hiện đúng. Mục còn thiếu dữ liệu, chưa kiểm hoặc có lỗi chưa được tính điểm.

| Điểm | Điều kiện bắt buộc | Bằng chứng lưu lại |
|---|---|---|
| 1 | Giao thức đúng 9 cấu hình 4-2 và 8 cấu hình 1-1, nguồn 1-4, mã chấm, ảnh và cấu hình đúng hash. | Đối chiếu protocol.json, SHA-256, trọng số chuyển giao, Adam trống và bước 0. |
| 2 | Cả 17 lượt hoàn thành, 245 rollout mỗi lượt, đủ 34 checkpoint đọc được ở 503.808 và 1.003.520 bước. | Kiểm tra bước, cấu hình và tensor hữu hạn, đối chiếu hash model cuối. |
| 3 | Log train đúng từng môi trường, không trộn phiên, không sai NOOP, không đếm thiếu bước cuối. | Kiểm tra lũy kế độ dài, chuỗi seed, cờ, luật cắt, tiến độ, tỷ trọng warp và các thành phần thưởng. |
| 4 | Đủ 51 JSON hợp lệ từ bộ chấm gốc, 1.020 lượt, mỗi model 20 lượt cho mỗi seed 2026, 123 và 731. | Kiểm tra checkpoint, số bước, NOOP theo seed, x trung bình, tỷ lệ cờ và ngưỡng 0,8. |
| 5 | Tái hiện độc lập trên cả 17 checkpoint cuối. | Chạy lại lượt đầu seed 2026 từng model bằng bộ chấm gốc, so NOOP, độ dài và x cuối. Kiểm thêm một bộ 20 lượt mỗi màn để so cả tỷ lệ thắng. |
| 6 | Toàn bộ test đạt và không hạ tiêu chuẩn. | Lưu kết quả pytest cho RNG, NOOP, gamma, bootstrap, cap, môi trường đánh giá sạch, hồi quy mới và tạo báo cáo. |
| 7 | So sánh 4-2 đúng các cặp B−A, C−B theo seed 11, 22, 33. | Kiểm lại sáu dòng chênh lệch, tỷ lệ cờ, lượt và bước warp, lần thắng đầu, cắt, khả năng đến chỗ rẽ, cụm 2.866 và trường hợp đổi dấu. |
| 8 | Phân tích 1-1 đúng hai ma trận 2×2. | Đối chiếu tám cặp thay một gamma, AUC, mốc 0,8, SD trước và sau chuẩn hóa, tỷ lệ chấm cuối. |
| 9 | Hình, video và demo dùng đúng dữ liệu, có thể trình bày và tái hiện. | Mở hai MP4 và demo, kiểm tra mốc 2.700 và 2.866, tổng và chiết khấu, 54 dòng đo chính sách mới, hình hành động và độ nhạy 1-4, liên kết tương đối. |
| 10 | Báo cáo cuối giải thích bằng chứng và giới hạn, bản sắp push tái hiện được và an toàn. | Đọc lại như người phản biện, ghi kết luận trung thực theo seed, chỉ rõ giới hạn hai quỹ đạo và thiên lệch bộ ảnh. Rà diff, xung đột, dữ liệu riêng tư, tệp tạm và thay đổi của nhóm. Xác minh lệnh từ bản sạch hoặc thư mục tạm. |

## Quy trình

**Theo dõi trực tiếp trong WSL.** `python -m scripts.ppo_watch` theo dõi hàng đợi hiện tại mỗi phút, cập nhật `watch.json` khi tiến trình thay đổi và tự thoát sau khi kiểm định. Nếu hàng đợi dừng sớm, bộ theo dõi ghi `queue_stopped` và thoát. Khi đủ 17 model và 1.020 lượt chấm, nó chạy pytest và phát lại độc lập, ghi `watch-tests.log` và `watch-replay.log`. Trạng thái `needs_content_review` yêu cầu kiểm tra nội dung tiếp theo. Bộ theo dõi không tự sửa code, chấm điểm định tính hay push. Khi khởi động lại máy, cần khởi động lại bộ theo dõi sau khi hàng đợi chạy.

**Lịch đánh giá trong ChatGPT Desktop.** Dùng dự án Mario-and-Peaches trên ổ D, chế độ Local để thấy các tệp chưa commit của đợt train. Lịch đánh giá cần kiểm tra `watch.json` và trạng thái thực tế trước khi chạy. Nếu bộ theo dõi đang kiểm định, đợi hoàn tất để tránh chạy trùng. Khi đủ kết quả, thực hiện các vòng đánh giá bên dưới. Chỉ bật một lịch đánh giá cho dự án.

Trong Ubuntu, chạy ở gốc repo trong môi trường Python dự án. `python -m scripts.ppo_review` kiểm tra tiến độ và dữ liệu đã có. Mã thoát 2 nghĩa là còn thiếu, 1 nghĩa là có lỗi. Khi đủ dữ liệu chạy `python -m scripts.ppo_review --replay` và `python -m pytest -q tests`. Mã 0 của script chỉ xác nhận phần kiểm tự động. Đọc, chạy thử và đánh giá riêng các nội dung định tính trước khi chốt điểm.

Ghi từng vòng vào `REVIEW-RESULT.md` trong thư mục này, kèm thời điểm, lệnh, số liệu kiểm tra, điểm từng mục, lỗi, thay đổi và kết quả kiểm lại. Khi có lỗi, phân biệt sai code, dữ liệu, cách tổng hợp và cách diễn giải. Sửa nguyên nhân, giữ bản cũ để truy vết và chạy lại phần chịu ảnh hưởng. Không thay bộ seed, chọn lọc kết quả hoặc chỉnh tiêu chí sau khi xem điểm. Nếu quy trình đúng nhưng giả thuyết sai thì ghi nhận phản ví dụ.

Chỉ khi đủ 10/10 mới commit và push công việc nhóm lên `origin/main` theo yêu cầu của Hiền. Đưa vào mã, test, kế hoạch, dữ liệu phân tích, hình, demo, cấu hình, kết quả, bản chốt cuối của từng model. Dùng đường dẫn cụ thể khi cần thêm checkpoint cuối đang bị ignore. Giữ checkpoint trung gian, thư mục thí nghiệm lỗi, tệp tạm, bí mật và log máy ở local. Kiểm tra các commit có sẵn và tích hợp thay đổi mới trên main an toàn, chạy lại phần kiểm bị ảnh hưởng trước khi push. Xác minh commit trên GitHub rồi dừng lịch theo dõi.
