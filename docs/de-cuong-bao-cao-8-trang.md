# Dạy Mario vượt màn bằng PPO và kiểm tra khả năng tự điều chỉnh mức khám phá

## Đoạn tóm tắt có thể dùng trong báo cáo

Nhóm tự cài đặt PPO actor–critic để điều khiển Mario từ bốn khung hình xám liên tiếp. Ba checkpoint cho màn 1-1, 1-4 và 2-4 đều hoàn thành 20/20 lượt theo giao thức của đề. Từ kết quả đó, nhóm đặt câu hỏi liệu PPO có thể học cách điều chỉnh mức khám phá theo tình huống. Trên màn 4-2, nhóm phát lại cùng một trạng thái, thay nút bấm đầu tiên rồi đo thay đổi về xác suất lấy cờ. Nhóm dùng dữ liệu này để học điểm quan trọng của trạng thái và ánh xạ điểm đó thành hệ số entropy của PPO. Trên tập giữ riêng, đối chứng ưu tiên lúc chính sách tự tin đạt PR-AUC 0,381, cao hơn hai mạng dự đoán. Trong thử nghiệm từ một checkpoint đã biết chơi, hệ số cố định đạt 45,0% cờ, hệ số thích ứng đạt 31,7%. Kết quả cho thấy nhận diện nơi hành động có ảnh hưởng và xác định nơi cần tăng khám phá là hai bài toán cần kiểm chứng riêng.

## Bố cục PDF

Ngân sách dưới đây gồm cả tóm tắt, hình, bảng, phân công và nguồn. Dùng đầu trang 1 cho tên đề tài và thành viên. Dành nhiều diện tích nhất cho hai bằng chứng trực quan: đường học có điểm nối khi resume và thí nghiệm thay một nút bấm tại cùng trạng thái. [Yêu cầu gốc, mục 5–7 và rubric CLO](../debai.md)

| Trang | Câu hỏi người đọc cần được trả lời | Nội dung và bằng chứng |
|---|---|---|
| 1 | Nhóm phải giải bài gì, tự đặt thêm câu hỏi gì? | Tóm tắt trên. Mô hình hóa quan sát, 7 hành động, reward véc-tơ 5 thành phần, điều kiện kết thúc/cắt ngắn. Vẽ một dòng từ ảnh RGB đến 4 ảnh xám 84×84, CNN, phân phối hành động và critic. Ghi vai trò từng màn: 1-1 bắt buộc, 1-4 thuộc danh sách bắt buộc chọn, 2-4 xin điểm thưởng, 4-2 dùng nghiên cứu. |
| 2 | Làm sao biết PPO được cài đúng? | Bảng ngắn “khối tự viết / lựa chọn dễ sai / test xác nhận” cho FrameSkip, GrayResize, ScalarizeReward, ActorCritic, GAE và PPO. Đi sâu vào một lỗi có hậu quả: Mario chết thì dừng bootstrap, bị cắt giữa chừng thì bootstrap từ **ảnh cuối trước reset**, đồng thời chặn GAE lan sang lượt mới. Giải thích critic lấy mục tiêu từ lợi thế thô và actor dùng tỉ số xác suất mới/cũ, clip, entropy. Phân biệt các khối nhóm viết với vòng thu mẫu và evaluator đề cấp. Ghi commit, lệnh và kết quả pytest thật. |
| 3 | Các màn nộp tái tạo và chấm thế nào? | Một hàng cho mỗi checkpoint, ghi nguồn trọng số, reward/shaping, γ, số bước thực, máy, thời gian, SPS và đường dẫn config. Đưa tham số chung vào chú thích để bảng vừa chiều ngang. Bên dưới dùng bảng kết quả ba seed/giao thức như bên dưới tài liệu này. Ghi rõ 1-4 chuyển giao từ 1-1 và nằm trong trần 10M bước. |
| 4 | Trong lúc học, điều gì đã thay đổi? | Một hình sáu ô, cùng trục bước tác tử: return, x, flag rate, entropy, approxKL, clipfrac. Chọn lần chạy 2-4, đánh dấu lúc resume; ghi cửa sổ làm mượt và phân biệt thống kê train với eval. Giải thích vì sao đổi tổng ngân sách làm lịch lr bật lên và KL, clipfrac cùng tăng. Bên cạnh hoặc bên dưới đặt bảng đối chứng γ trên 1-1: hai giá trị, hai seed train, cùng 3M bước. γ=0,90 đạt mốc 80% sớm hơn ở cả hai seed; γ=0,99 thắng thêm một lượt ở mỗi seed khi chấm cuối. Phân biệt tốc độ học và chất lượng cuối. [Đường học và đối chứng](noi-dung-slide-10-phut.md) |
| 5 | Khi thất bại, Mario đã làm gì? | Với 1-4, đặt dải ảnh cuối lượt cạnh phân bố x; 5/6 lượt thua của bản cơ sở dừng sát rìu. Với 2-4, nêu 12/100 lượt thua ở 1M và kết quả 98/100 sau train tiếp; cả ngân sách và lịch lr đều đổi. Tóm tắt so sánh chuyển giao với học từ đầu ở cùng ngân sách. Kết trang bằng 4-2: 56/100 lượt một checkpoint mắc ở vùng warp có x lớn hơn x lấy cờ. Đây là lý do nhóm chuyển từ đo “đi được bao xa” sang đo “đổi hành động ở đây có tác động gì”. [Ảnh 1-4](../figures/bao-cao/that-bai-1-4.png) · [Phân bố 2-4](../figures/bao-cao/phan-bo-2-4.png) |
| 6 | Làm sao tạo một tham số thay đổi theo trạng thái? | Kể lượt 21, bước 242 qua một bảng bảy nút. Chính sách gán 92,5% cho thả nút, thắng 0/30 khi ép thả; ba nút có A đều thắng 9/30. Định nghĩa D là hiệu tỷ lệ thắng cao nhất và thấp nhất. Ví dụ này có D=0,30, dưới ngưỡng nhãn D≥0,5 đã khóa. Vẽ chuỗi “phân nhánh → nhãn D → mạng học u(s) từ 512 đặc trưng → β(s)=0,003+0,027u(s) → cập nhật PPO”. Công thức ánh xạ do nhóm chọn. Trong loss thực sự dùng trung bình của tích β(s)H(s) theo từng mẫu. [Hình bảy nút](../results/ppo-validation/chi21/Chi-21-actions.png) · [Code](../mario_ppo/ppo_adaptive.py) |
| 7 | Tín hiệu có dự đoán đúng và có giúp Mario chơi tốt hơn? | Chia thành hai bảng nhỏ. Bảng A dùng PR-AUC để chấm xếp hạng trạng thái trên 92 trạng thái/47 lượt, 17 dương. Bảng B dùng số cờ để chấm PPO với cùng ngân sách cho từng nhánh. Giải thích đối chứng xáo giữ các giá trị β nhưng đổi trạng thái được nhận chúng. Báo riêng thử nghiệm từ C11 đã biết chơi và thử nghiệm chính thức từ 1-4. Các số cần dùng ở dưới. |
| 8 | Nhóm học được gì, chi phí bao nhiêu, ai làm gì? | Nửa trang cho các hướng đã thử và giới hạn. Một đoạn về chi phí thu nhãn và cập nhật PPO. Một bảng bốn dòng ghi đóng góp cùng sản phẩm người kế tiếp đã dùng. Chốt bằng kết luận thực nghiệm và một thí nghiệm tiếp theo đủ sức phân biệt giả thuyết. Dành chỗ cuối trang cho nguồn thuật toán và liên kết tới commit, log, cấu hình, video. |

### Bảng ngắn cho trang 3

| Màn | 20 lượt, seed 2026 theo đề | 100 lượt bổ sung, seed 2026 | 20 lượt bổ sung, seed 7 |
|---|---:|---:|---:|
| 1-1 | 20/20 | 100/100 | 18/20 |
| 1-4 | 20/20 | 100/100 | 20/20 |
| 2-4 | 20/20 | 98/100 | 20/20 |

Ngưỡng vượt là 16/20. Khi chấm, evaluator lấy mẫu hành động, dùng 0–30 NOOP đầu lượt, tắt shaping và chuẩn hóa thưởng. Nêu rõ chỉ ảnh đi vào mạng. Tọa độ x và thông tin chạm cờ phục vụ đo lường; ghi đúng chỗ dùng chúng nếu có shaping lúc train. Nêu nguồn checkpoint nội bộ và cách tách chế độ train/eval. [Giao thức và kết quả](noi-dung-slide-10-phut.md)

### Số liệu cho trang 7 và cách diễn giải

- **Chấm mô hình dự đoán.** Mạng học từ 116 trạng thái đạt 0,284 PR-AUC; mạng học từ 226 trạng thái đạt 0,250; entropy thấp đạt 0,381. Hiệu mới trừ cũ là −0,035, khoảng bootstrap 95% theo lượt gốc [−0,163; +0,055]. Chưa xác định được tác động của dữ liệu bổ sung. Dự đoán đã cố định trên Git trước khi mở nhãn, checksum khớp. File khóa và dấu mở nhãn cùng xuất hiện trong một commit. [Kết quả](../results/ppo-validation/holdout2/RESULTS.md) · [Lịch sử bàn giao](../results/ppo-adaptive/hien-v2/wave2/linh-holdout2-submission/README.md)
- **Chấm tác tử từ C11.** Sau 8.192 bước bổ sung cho mỗi cấu hình và seed, β cố định đạt 45,0% cờ, β(s) đạt 31,7%, β xáo đạt 28,3%. β(s) kém cố định ở cả ba seed; so với xáo, thắng một, hòa một, thua một. β trung bình của nhánh thích ứng khoảng 0,0069, thấp hơn mốc cố định 0,01. Khoảng cách với mốc cố định có thể bao gồm tác động của cả mức β trung bình. [Bảng theo seed](../results/ppo-adaptive/hien-v2/wave2/results/README.md)
- **Chấm chính thức từ 1-4 sang 4-2.** Cả năm nhánh đều 0/180 trên holdout. 8.192 bước ở cấu hình này chỉ tương ứng hai lần cập nhật theo rollout. Trong các lượt train dài, cờ sớm nhất quan sát được ở khoảng 188 nghìn bước. Kết quả sàn khiến phép thử thiếu sức phân biệt. Không dùng thời điểm 188 nghìn như một ngưỡng đảm bảo thành công. [Kết quả chính thức](../results/ppo-validation/round3-holdout/RESULTS.md)

### Các hướng phụ nên xuất hiện trong một bảng, mỗi hướng một kết luận

| Hướng | Điều đáng giữ trong PDF |
|---|---|
| Pilot phân nhánh | 840/840 nhánh giúp kiểm tra quy trình; tách pilot khỏi bộ chấm. Wave 1 mở rộng lên 100 lượt gốc, 9.450 nhánh. Đây là chi phí thực của việc tạo dữ liệu có nhãn. [Báo cáo kiểm chứng](../results/ppo-validation/REPORT.md) |
| UCB/PBT để chọn β | Cả 28 lượt kiểm ngắn đều cho tỷ lệ 1,0. Bảng validation bão hòa khiến việc chọn cấu hình thiếu căn cứ. [Pilot điều khiển β](../results/ppo-adaptive/REPORT.md) |
| Tìm một cặp lr và β cố định | Random search tìm được 27/40 ở validation, cấu hình mốc đạt 1/40. Mỗi lượt tìm gắn với một seed train. Bảng hiện có 5/5 điểm khởi đầu, 5/5 random và 0/5 lượt Bayes tiếp theo. Ghi rõ phần đã triển khai, phần có kết quả và chi phí tìm kiếm. [Bảng từng lượt](../results/ppo-validation/bayes/RESULTS.md) |
| Shaping và học chuyển giao | Dùng cặp đối chứng khớp ngân sách cho chuyển giao. Với shaping, nếu seed và ngân sách cùng đổi, kết luận chỉ áp dụng cho checkpoint quan sát. [Đối chứng và giới hạn](noi-dung-slide-10-phut.md) |

### Ba chi tiết để đáp ứng phần “đạt quá yêu cầu”

1. **Phân tích độ phức tạp bằng số liệu của nhóm.** Với N môi trường, T bước và E epoch, một rollout có B=NT mẫu; PPO xử lý EB lượt mẫu qua mạng, tương ứng E×M minibatch update nếu chia M minibatch mỗi epoch. Cấu hình 16×256, 4 epoch, 8 minibatch cho 4.096 mẫu mới và 32 minibatch update. Phân nhánh ở S trạng thái với 7 nút, K seed cần 7KS lượt tiếp diễn, chưa kể phát lại tiền tố và lượt đối chứng. Chi phí bước mô phỏng còn phụ thuộc độ dài từng lượt. Đây là lý do nhóm muốn dự đoán u(s) từ một lần chạy mạng.
2. **Thể hiện hợp tác qua bàn giao cụ thể.** Hiền ghi cách thu và kiểm nhánh; Linh ghi cách dùng bộ đó để học và khóa mô hình; Chi ghi cách nạp mô hình, ghép β theo mẫu và kiểm đối chứng; Cúc ghi cách giữ nhãn, kiểm ID và chấm ngoài mẫu. Mỗi người bổ sung phần PPO gốc đã làm và rà kết quả đầu ra của người trước. Kết luận chung có thể dùng: “Nhóm đo được lúc thay nút bấm làm đổi xác suất thắng. Quy tắc tăng khám phá ở những lúc đó chưa cải thiện số cờ trong các phép thử đã chạy.”
3. **Chốt bằng phép thử có thể bác bỏ giả thuyết.** Một đề xuất là khởi tạo từ checkpoint có cả thắng lẫn thua; so β(s), β xáo và β hằng bằng trung bình train của β(s), cùng seed, số bước và giao thức. Chọn ngân sách bằng validation độc lập, khóa trước khi chấm trên seed mới. Đặt đề xuất ở mục hướng tiếp theo.

### Các việc cần chốt trước khi xuất PDF

- Chạy pytest ở commit sẽ nộp, lập bảng riêng cho wrappers, model, GAE, PPO và pipeline. README và slide cũ ghi tổng test khác nhau; lấy kết quả thực thi cùng phạm vi làm căn cứ.
- Đọc config, progress.csv, evals.csv và JSON chính thức của đúng ba checkpoint nộp. Giữ rõ đơn vị bước tác tử, số lượt đánh giá, seed train và seed eval. Với máy Kaggle thiếu thông tin phần cứng hoặc thời gian chỉ suy từ SPS, ghi rõ nguồn và đánh dấu ước tính.
- Xuất hình sáu chỉ số ở kích thước in thực, ghi đơn vị trục, đánh dấu resume, chú thích reward dùng cho đường return. Mỗi hình có một đoạn ngắn nêu hiện tượng, bằng chứng và điều có thể kết luận. Tránh gán nguyên nhân chết từ riêng tọa độ x.
- Kiểm tra PDF tối đa 8 trang. Mục 7 của đề còn yêu cầu ZIP có mã, config, progress/evals, checkpoint, JSON/video chính thức, PDF và slide. Bảng thực nghiệm chi tiết để ở repo kèm commit, giữ bằng chứng cho các kết luận chính ngay trong PDF.
