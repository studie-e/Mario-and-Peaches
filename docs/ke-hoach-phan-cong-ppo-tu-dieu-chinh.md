# Nhóm 10 · Kế hoạch học cách điều chỉnh PPO trên Mario 4-2

**Bản phân công ngày 21/12/2026 · Hiền, Chi, Cúc, Linh**

> **Câu hỏi bảo vệ** — Một hành động mà PPO gần như bỏ qua từng cứu được Mario. Khi thử lại nhiều lần, hành động đó có còn tốt? Nếu có, liệu mạng có thể tự nhận ra lúc cần khám phá chỉ từ bốn ảnh đầu vào?

**Quyết định đề xuất.** Làm đủ các hướng theo từng vòng. Sáng 22/12 ưu tiên bằng chứng có thể trình bày ngay. Sau đó kiểm tra dự đoán trên lượt mới, đưa dự đoán vào PPO, rồi mới so sánh các cách học siêu tham số. Không tính một hướng là hoàn thành chỉ vì đã viết code.

## 1. Bảng giao việc có thể gửi ngay

| Người | Phần chịu trách nhiệm | Trước 09h00 sáng mai | Khi hoàn thành cả kế hoạch |
|---|---|---|---|
| **Hiền** | Tạo dữ liệu, kiểm tra tái lập, tích hợp | Phát lại B11, chạy bảy hành động, giao CSV và tốc độ đo được | Bộ phân nhánh dùng chung, thí nghiệm phân kỳ do thưởng, Population Based Training và tổng hợp bản cuối |
| **Chi** | Thuật toán PPO và các đối chứng | Thử độc lập lượt 2 của Chi, kiểm tra công thức entropy theo trạng thái | PPO với β(s), loss phụ, meta-gradient và các test tương đương PPO gốc |
| **Cúc** | Thiết kế thí nghiệm và đánh giá | Khóa seed, chạy lượt 21 của Chi, tính xác suất thắng từng hành động | Đánh giá ngoài mẫu, Bayesian Optimization, so sánh chi phí và kiểm định kết luận |
| **Linh** | Mô hình dự đoán, giải thích và trực quan | Mở demo, dựng biểu đồ bảy hành động, kiểm tra trên dữ liệu mẫu | Logistic Regression, Random Forest, MLP, phân tích neuron, ghép mạng và demo cuối |

**Phần phối hợp.** Hiền phụ trách bộ điều khiển bandit, Linh phụ trách bộ điều khiển bằng RL, Chi cung cấp giao diện áp dụng tham số, Cúc giữ tập đánh giá độc lập. Nếu chỉ có một máy dùng được, Hiền quản lý hàng đợi. Chi và Cúc giao cấu hình cho Hiền, tránh chạy ba bản trùng trên cùng CPU.

## 2. Sáng mai · 07h30–11h30

Giờ đề xuất theo giờ Việt Nam. Nếu giờ bảo vệ sớm hơn, giữ lại ít nhất 45 phút cuối để tập và kiểm tra máy trình chiếu.

| Giờ | Hiền | Chi | Cúc | Linh |
|---|---|---|---|---|
| 07h30–07h45 | Chốt commit, tạo thư mục kết quả, chia script | Kiểm mã nút, frame skip, checkpoint của Chi | Ghi giao thức, seed và điều kiện dừng trước khi xem kết quả | Mở HTML ngoại tuyến, chuẩn bị đồ thị và slide dự phòng |
| 07h45–08h10 | Phát lại B11 đến trước bước 189, xuất hàm thử chung | Kiểm lượt 2, bước 248 | Kiểm lượt 21, bước 242 | Đọc mẫu CSV, kiểm tổng bảy xác suất bằng 1 |
| 08h10–09h00 | Chạy B11, ghi thời gian và báo tiến độ | Chạy lượt 2, viết test β hằng | Chạy lượt 21, kiểm đủ từng bộ bảy hành động | Dựng biểu đồ xác suất chọn và tỷ lệ thắng, ghi mẫu số |
| 09h00–09h30 | Ghép dữ liệu, kiểm trùng và thiếu | Kiểm độc lập một nhánh, giải thích vì sao thay entropy | Tổng hợp từng trạng thái, ghi cả phản ví dụ | Xuất hình tĩnh và demo có nút ẩn kết quả |
| 09h30–10h30 | Chốt số liệu và bản báo cáo | Viết slide phương pháp, tách điều đã thử và đề xuất | Viết slide kết quả, giới hạn, chuẩn bị phản biện | Hoàn thiện slide và kiểm tra hiển thị |
| 10h30–11h30 | Kiểm tra file nộp, sao lưu | Thuyết trình thử phần thuật toán | Hỏi phản biện và kiểm lại số liệu | Điều khiển demo, kiểm tra bản offline và thời lượng |

### Mốc dừng để kịp bảo vệ

- **08h10.** Nếu nhánh gốc chưa khớp, dừng phân nhánh cho ca đó. Dùng dữ liệu cũ đã kiểm chứng. Không đổi seed để tìm ca thắng.
- **08h20.** Đo thời gian thực để hoàn thành một bộ bảy nhánh trên mỗi máy, gồm cả phát lại. Chỉ bắt đầu bộ tiếp theo nếu còn đủ thời gian. Chia song song theo trạng thái hoặc seed, không chia theo hành động nhanh hay chậm.
- **09h00.** Chốt dữ liệu cho slide. Chỉ so sánh các bộ đủ bảy hành động trên cùng seed tiếp diễn. Ghi số bộ thiếu và nguyên nhân. Có thể trình bày một ca đủ dữ liệu và hai ca minh họa.
- **09h30.** Không đổi bộ chấm, checkpoint nộp hoặc bắt đầu train dài. Nếu chưa có dữ liệu lặp, trình bày đúng ba cặp phát lại, không công bố hành động nào có xác suất thắng cao nhất.

## 3. Giao thức chung cho thí nghiệm bảy hành động

### 3.1. Ba mốc cần tái hiện

| Mã | Mô hình và lượt gốc, seed 2026 | NOOP đầu | Bước đếm từ 1 | Gốc → thay thế | Kết quả đã có |
|---|---|---:|---:|---|---|
| B11-01 | 4-2-B-s11, lượt 1 | 26 | 189 | Phải + A + B → thả nút | Thua ở bước 1.979 → thắng ở 408 |
| Chi-02 | Chi 4-2 1M, lượt 2 | 5 | 248 | A → trái | Thua ở 2.000 → thắng ở 401 |
| Chi-21 | Chi 4-2 1M, lượt 21 | 5 | 242 | Phải + A + B → phải + B | Thắng ở 422 → thua ở 2.000 |

Ba ca đã được chọn sau khi thử nhiều phương án. Chúng chỉ là dữ liệu thăm dò. B11 từng gán khoảng 0,003429% cho việc thả nút. Đây là xác suất chọn hành động tại một trạng thái, chưa cho biết xác suất thắng nếu thả nút.

1. Khóa checkpoint, phiên bản thư viện và hash. Dùng môi trường đánh giá sạch. Phát lại đúng chuỗi gốc tới ngay trước hành động cần can thiệp. Kiểm cả ảnh, vị trí và hành động mạng đề xuất. Lưu mã băm của chồng bốn ảnh. Không dựa riêng vào x.
2. Chạy một lượt đối chứng giữ nguyên chuỗi RNG gốc, so kết quả cuối với bản ghi. Đối với Chi, phải tính cả số lần lấy mẫu của các lượt trước. Hai script kèm ZIP đã xử lý phần này.
3. Mỗi lần thử khôi phục cùng trạng thái. Nếu chưa lưu được toàn bộ giả lập, wrapper và bộ đệm ảnh, phát lại tiền tố từ đầu. Luôn lấy mẫu tại bước can thiệp rồi mới ghi đè. Bảy lựa chọn theo thứ tự `simple` là 0 thả nút, 1 phải, 2 phải + A, 3 phải + B, 4 phải + A + B, 5 A, 6 trái.
4. Sau quyết định đó, dùng seed tiếp diễn đã chốt cho các lần lấy mẫu tiếp theo, cùng seed cho cả bảy nhánh của một bộ. Mạng tự chơi tới kết thúc hoặc hết số bước còn lại trong giới hạn 3.000. Ghi riêng kết thúc thật, hết giờ và lượt bị gián đoạn. Dùng `flag_get` xác nhận thắng.
5. Đề xuất ba seed thăm dò 4101, 4102, 4103. Một vòng đủ ba trạng thái × bảy hành động × ba seed là **63 nhánh**, chưa kể ba đối chứng gốc. Nếu còn thời gian, chạy tiếp các bộ đầy đủ 4104–4105. **Ba trạng thái vẫn chỉ là ba mẫu đầu vào**, kể cả khi đã chạy 105 nhánh.

### 3.2. Giao dữ liệu giữa bốn người

Thư mục đề xuất `results/ppo-adaptive/<run_id>/`. Mỗi máy ghi vào thư mục con riêng. Các tên dưới đây là đầu ra cần tạo.

| Tệp | Người ghi | Trường tối thiểu |
|---|---|---|
| `protocol.json` | Cúc | Commit, checkpoint SHA-256, seed, quy tắc chọn trạng thái, giới hạn bước, tiêu chí so sánh |
| `states.csv` | Hiền | state_id, checkpoint, episode, prefix_seed, noops, step, obs_hash, split, p0…p6, entropy, critic |
| `features.npz` | Hiền | state_id, đặc trưng CNN 512 chiều trước hành động. Chỉ một hàng cho một trạng thái |
| `branches.csv` | Mỗi máy | state_id, continuation_seed, action, flag, end_x, steps_left_used, prefix_steps, elapsed_s, stop_reason, valid |
| `metrics.csv` | Cúc | state_id, số bộ hợp lệ, q0…q6, H, D, R, khoảng bất định và cách tính |
| `predictions.csv` | Linh | state_id, split, model, score, nhãn thực, phiên bản đặc trưng |
| `train.csv` | Chi | run_id, seed, cấu hình, ngân sách tích lũy, β trung bình và phân vị, entropy, KL, loss, cờ và kẹt |
| `REPORT.md` | Hiền tổng hợp | Số liệu theo seed, chi phí, kết luận, giới hạn, đường dẫn gốc và người kiểm tra |

Khóa duy nhất của mỗi nhánh là `(state_id, continuation_seed, action)`. Cúc loại bản trùng, giữ lý do cho mọi hàng không hợp lệ. Đặc trưng tuyệt đối không chứa kết quả tương lai, tọa độ cuối, mã lượt hoặc nhãn thắng. Cùng trạng thái, cùng lượt gốc hay cùng ảnh lặp lại phải nằm chung một tập dữ liệu.

## 4. Công việc chi tiết sau buổi sáng

### Hiền · Tạo dữ liệu, học lịch điều chỉnh và tích hợp

1. **Tạo bộ phân nhánh dùng chung.** Tách phần nạp checkpoint, khôi phục trạng thái và chạy tiếp trong hai script mẫu thành `scripts/branch_42.py`. Bổ sung kiểm tra từng lần reset, seed và hash. Ghi từng bộ hoàn tất để chạy tiếp được sau khi dừng.
2. **Mở rộng mẫu.** Dùng B11, C11, C33 và một checkpoint giữ riêng. Chọn các mốc theo quy tắc chốt trước trên lượt mới, gồm chạy thẳng, chuẩn bị nhảy và sau chỗ rẽ. Không chọn toàn bộ mẫu dựa trên việc biết lượt đó thua. Cung cấp đặc trưng của một bộ mã hóa đóng băng chung để các chiều có cùng ý nghĩa giữa checkpoint.
3. **Kiểm tra hiện tượng 3,77 điểm thưởng.** Nếu tái tạo được lần học seed 11, lưu trạng thái trước đợt cập nhật thứ 39, ngay sau 155.648 bước. Lưu cả optimizer, RNG, bộ chuẩn hóa, dữ liệu rollout và trạng thái môi trường nếu có thể. Chạy đối chứng không đổi gì hai lần. Chỉ sau khi khớp mới thử giữ, giảm nửa hoặc bỏ phần thưởng vượt trần trong đợt đó rồi dùng chung một luật về sau. So gradient, KL, phân kỳ hành động và điểm cuối. Hai checkpoint 503.808 và 1.003.520 không đủ để quay ngược về mốc này.
4. **Bandit.** Bắt đầu với ba mức β cố định 0,003, 0,01, 0,03. Tại các mốc bằng nhau, chọn mức tiếp theo bằng UCB hoặc Thompson sampling, cập nhật từ thay đổi tỷ lệ cờ trên validation riêng. Ghi cả số lần thử từng mức và chi phí đánh giá. So với lịch cố định và chọn ngẫu nhiên vì khả năng của PPO thay đổi trong quá trình học.
5. **Population Based Training.** Khi có máy trống, dùng nhóm nhỏ bốn bản cùng ngân sách mỗi vòng. Xếp theo validation, sao chép trạng thái mô hình, optimizer và thông tin lịch học từ bản tốt sang bản yếu, thay đổi một tham số trong miền cho phép. Lưu nguồn từng lần sao chép. Tính tổng bước của cả quần thể kể cả bản bị thay.
6. **Bàn giao.** Ghép kết quả, kiểm tra từ bản sao sạch và quản lý phiên bản. Chỉ đưa model mới vào danh sách ứng viên sau khi chấm nguyên bản. Giữ ba checkpoint nộp hiện tại.

**Đạt khi** nhánh gốc tái hiện được, không trùng dữ liệu, có tổng chi phí theo phương pháp và mọi dòng kết quả truy về được checkpoint, seed và lệnh chạy.

### Chi · Học hệ số entropy theo trạng thái và kiểm tra PPO

1. **Phiên bản chuẩn.** Tạo mô-đun thử nghiệm riêng. Giữ mặc định hiện tại của `mario_ppo/ppo.py` và `train.py`. Kiểm tra khi β = 0,01 hằng và trọng số loss phụ bằng 0 thì loss, gradient và cập nhật khớp bản gốc trên cùng batch.
2. **β phụ thuộc trạng thái.** Nhận điểm u(s) trong [0,1] từ mô hình Linh đã huấn luyện và đóng băng. Thử β(s) = 0,003 + 0,027 × u(s). Tính β cho từng mẫu, ngắt gradient qua mô hình dự đoán. Thay thành phần entropy bằng **−mean[β(s) × H(π tại s)]**. Không nhân hai số trung bình tách rời. Kiểm tra biên, shape, thứ tự xáo minibatch và không có NaN.
3. **Kiểm tra giả thuyết khám phá.** So sánh PPO gốc, β cao cố định, β hằng bằng mức trung bình trên tập train, β bị xáo giữa các trạng thái và β(s) học được. Điểm D cao có thể phản ánh một hành động nguy hiểm mà mạng đã tránh tốt. So thêm dự đoán R nếu đủ dữ liệu.
4. **Loss phụ từ các nhánh.** Tạo phân phối mục tiêu từ q của bảy hành động trên tập train, giảm trọng số khi ít mẫu hay độ bất định cao. Thử cross-entropy phụ với λ_aux riêng, tách khỏi λ GAE. Dữ liệu ép nút chỉ dùng ở loss phụ. Giữ batch PPO chuẩn lấy từ hành động mạng tự chọn. So sánh lấy nhánh ngẫu nhiên với lấy nhánh có chủ đích ở cùng chi phí.
5. **Meta-gradient.** Thử trước với một tham số liên tục như β có giới hạn. Tạo một bước cập nhật PPO khả vi trên batch học, tính mục tiêu ngoài bằng surrogate có lợi thế từ lượt validation độc lập và thưởng nhiệm vụ cố định. Kiểm tra gradient bằng sai phân hữu hạn trên batch nhỏ. Điểm cờ rời rạc dùng để chấm, không truyền gradient trực tiếp qua trò chơi. Khi ổn mới tách thử γ GAE hoặc λ.
6. **Bàn giao.** Cấu hình bật/tắt từng cải tiến, test hồi quy, bảng thay đổi KL, entropy, số cờ, tỷ lệ kẹt và tổng bước. Linh kiểm tra hình dạng đặc trưng vào mạng.

**Đạt khi** tắt cải tiến khôi phục PPO gốc, cơ chế bật thật sự thay đổi gradient theo trạng thái và đánh giá cuối không cần ép nút hay đọc thông tin tương lai.

### Cúc · Thiết kế đối chứng, thống kê và tìm siêu tham số

1. **Khóa dữ liệu trước.** Tách bộ dùng để phát hiện, validation để chọn phương pháp và tập chấm cuối. Giữ cả lượt gốc trong một tập. Dành ít nhất một checkpoint chưa dùng chọn mô hình để kiểm tra chuyển giao. Ghi seed trong `protocol.json`. Ba ca minh họa ở mục 3 không được đưa vào tập xác nhận độc lập.
2. **Tính chỉ số.** Với qₐ là tỷ lệ lấy cờ sau khi ép hành động a và πₐ là xác suất mạng gán trước can thiệp, tính H = −Σ πₐ ln πₐ, D = max qₐ − min qₐ, R = max qₐ − Σ πₐqₐ. H đo mức phân tán, D đo mức phụ thuộc vào hành động, R ước lượng cơ hội thắng bỏ lỡ. Dùng quy ước 0 ln 0 = 0.
3. **Giảm thiên lệch chọn hành động.** Dùng một nhóm seed tiếp diễn để chọn hành động tốt, nhóm khác để đo chênh lệch với chính sách. Khi ước lượng độc lập, chênh lệch có thể âm, giữ nguyên kết quả. Với ba lần lặp chỉ báo số thắng trên tổng số và khoảng bất định, chưa xếp hạng chắc chắn. Khi đủ lượt, bootstrap theo lượt gốc và báo chênh lệch ghép cặp theo seed train.
4. **Bayesian Optimization.** Dùng cùng hàm mục tiêu validation cho mọi cấu hình. Bắt đầu với lr và β, chọn một số điểm khởi đầu phủ miền, sau đó mô hình hóa kết quả để đề xuất cấu hình mới. So với random search có cùng số lượt và tổng chi phí. Chỉ thêm tham số khi từng nhóm đã kiểm tra riêng.
5. **Đánh giá cuối.** Dùng checkpoint cuối ở ngân sách đã khóa. Chấm bằng `mario_ppo.evaluate` nguyên bản, 20 lượt cho mỗi seed đánh giá. Báo tách theo seed train và seed chấm. Không đưa seed chấm cuối vào bộ điều khiển. Giữ các bản thất bại trong bảng.
6. **Bàn giao.** Một bảng kết quả có cả số mẫu, chi phí và độ bất định. Viết sẵn câu trả lời cho hai câu hỏi “Có chọn ca đẹp không?” và “Cải thiện có phải vì dùng thêm bước mô phỏng không?”.

**Đạt khi** mỗi kết luận có đối chứng, mỗi tỷ lệ có mẫu số và có thể chỉ rõ dữ liệu nào được dùng để chọn cấu hình.

### Linh · Học dự đoán, phân tích mạng và demo

1. **Demo trước.** Trên cùng một trạng thái, một biểu đồ thể hiện xác suất chọn từng nút của actor, biểu đồ còn lại thể hiện số lần thắng trên số lần thử từng nút. Hiện số lượt thực, phân biệt ô chưa chạy với ô 0 thắng. Chuẩn bị hình tĩnh nếu HTML không mở được.
2. **Dự đoán trạng thái quan trọng.** Dùng đặc trưng ảnh 512 chiều trước hành động. Mốc so sánh gồm dự đoán hằng, chọn ngẫu nhiên, ưu tiên entropy cao và ưu tiên entropy thấp. Thử Logistic Regression có regularization, Random Forest giới hạn độ sâu và MLP nhỏ. Chuẩn hóa bằng thống kê tập train. Làm thêm phiên bản chỉ dùng entropy để so công bằng.
3. **Nhãn và đánh giá.** Với nhãn nhị phân, Cúc khóa ngưỡng D trước khi mở tập kiểm tra. Đề xuất D ≥ 0,5. So PR-AUC và tỷ lệ trạng thái quan trọng trong 20% điểm cao nhất. Nếu dự đoán D hoặc R liên tục, báo MAE và tương quan thứ hạng. Nếu chỉ có một lớp hoặc quá ít lượt độc lập, báo thiếu dữ liệu. Không coi hàng trăm nhánh của ba trạng thái là hàng trăm mẫu train.
4. **Can thiệp neuron.** Trên tập phát hiện, chọn nhóm 1, 5, 10 đặc trưng trong lớp 512 chiều. Đặt về 0 khi suy luận và so với nhiều nhóm ngẫu nhiên cùng kích thước, mức kích hoạt tương đương. Đo thay đổi xác suất hành động, critic và số cờ trên lượt giữ riêng. Không gán tên chức năng cho neuron chỉ từ tương quan.
5. **Ghép mạng.** Dùng B11 và C11 để tạo bốn cặp encoder/actor gồm B/B, B/C, C/B, C/C. Giữ critic theo encoder. Xác nhận hai cặp gốc cho đúng logits. Nếu ghép chéo kém, thử đóng băng encoder và huấn luyện lại đầu actor với ngân sách bằng nhau. Phân biệt không tương thích biểu diễn với chất lượng từng phần.
6. **Bộ điều khiển bằng RL.** Mỗi khoảng cập nhật, nhận thống kê đã có tới thời điểm đó, chọn tăng, giữ hoặc giảm một tham số trong biên. Tín hiệu học là thay đổi điểm validation cố định ở khoảng tiếp theo. Thử trên nhiều quá trình học độc lập, so với bandit và lịch đơn giản. Không huấn luyện controller chỉ từ ba tình huống can thiệp.
7. **Bàn giao.** Mô hình dự đoán, bộ chuẩn hóa, danh sách chia tập, biểu đồ và một trang giải thích cách đọc. Chi thử tải mô hình và tính β trên cùng batch để đối chiếu.

**Đạt khi** báo cáo được hiệu quả trên lượt chưa từng thấy và demo phân biệt rõ xác suất chọn hành động với tỷ lệ thắng sau can thiệp.

## 5. Học những tham số nào và theo thứ tự nào?

Các khoảng dưới đây là **đề xuất ban đầu** để nhóm chốt trước khi chạy. Mốc gốc lấy từ B11 màn 4-2. Không thay cả tám đồng thời ở vòng đầu vì sẽ khó giải thích yếu tố nào tạo ra khác biệt.

| Ưu tiên | Tham số | Mốc B11 | Miền thăm dò | Người chính | Kiểm tra bắt buộc |
|---|---|---:|---|---|---|
| 1 | Hệ số entropy β | 0,01 | 0,003–0,03 | Chi và Linh | Học theo trạng thái, đối chứng cùng β trung bình |
| 2 | Learning rate ban đầu | 0,00025 | 0,00005–0,0005 | Cúc | Ghi cả lịch giảm và KL sau cập nhật |
| 2 | Clip PPO | 0,2 | 0,1–0,3 | Hiền | Theo dõi clip fraction, giữ cách clip critic nhất quán |
| 3 | γ GAE | 0,99 | 0,90–0,999 | Chi | Khóa γ chuẩn hóa ở 0,99 để tách tác động |
| 3 | λ GAE | 0,95 | 0,85–0,99 | Chi | Kiểm tra bootstrap ở lượt bị cắt |
| 4 | Thưởng cờ | 10 | 5–30 | Cúc | Đo cờ bằng bộ chấm độc lập |
| 4 | Thưởng tiến độ | 0,01 | 0–0,02 | Hiền | Ghi rõ cap và thưởng x cơ sở |
| 4 | Phạt kẹt mỗi bước | 0,05 | 0–0,10 | Hiền | Cố định ân hạn 30 và cắt 150 |

Bộ điều khiển chỉ đọc dữ liệu đã có như tỷ lệ cờ, entropy, KL, value loss, tỷ lệ kẹt và mức tiến bộ gần đây. **Không thưởng controller bằng tổng điểm do chính nó được phép thay đổi.** Dùng tỷ lệ lấy cờ khi validation với luật cố định. Triển khai giao diện chung nhận thống kê và trả cấu hình trong biên. Ghi lần đổi, giá trị cũ, giá trị mới và chi phí kiểm tra.

## 6. Lịch nhiều buổi và ngân sách

| Vòng | Khoảng thời gian dự kiến | Điều kiện để chốt |
|---|---|---|
| 0 | Sáng 22/12 | Demo chạy được, có số liệu gốc và nêu rõ số bộ bảy hành động đã hoàn tất |
| 1 | 1–2 buổi tiếp | Có thể tái hiện nhánh gốc và ước lượng chi phí. Thử trước 12 lượt mới × 2 trạng thái × 7 nút × 5 lần = 840 nhánh. Mẫu này chủ yếu dùng kiểm đường chạy |
| 2 | 1–3 buổi tùy tốc độ | Chốt 100 lượt gốc, mỗi lượt tối đa 2 trạng thái. Giới hạn 9.800 nhánh theo mục 6.1. Báo riêng kết quả trên B33 |
| 3 | Sau khi có dữ liệu vòng 2 | Chạy thử 8.192 bước từng cấu hình, đối chiếu PPO gốc. Sau đó so β học được, β cố định và các đối chứng. Làm phân tích neuron, ghép mạng song song |
| 4 | Khi đã đo được chi phí vòng 3 | So loss phụ, bandit, tìm kiếm Bayes và PBT. Thử meta-gradient và RL controller khi đủ lượt học độc lập. Mỗi phương pháp báo riêng chi phí tìm và chi phí chấm |
| 5 | Sau khi khóa phương pháp | Lặp trên ít nhất ba seed train mới nếu ngân sách cho phép, đánh giá trên seed giữ riêng, công bố kết quả thuận và nghịch |

**Ước tính để quyết định có đủ máy.** Giả sử mỗi máy xử lý 100–140 bước train/giây như mức tham khảo cũ, một bản 1.003.520 bước tốn 1,99–2,79 giờ máy. Năm cấu hình × ba seed train cần khoảng **30–42 giờ máy** chỉ riêng phần học. Chia đều trên ba máy tương đương khoảng 10–14 giờ thực trong điều kiện lý tưởng. Chưa gồm phân nhánh, chấm, tìm tham số và tải tệp. Tốc độ phân nhánh cần đo riêng.

- Pilot ghi 315 nhánh sau 1.766 giây với 7 tiến trình trên máy Hiền. Nếu giữ được tốc độ này, 9.800 nhánh mới cần khoảng 15 giờ 16 phút trên một máy. Thời gian phụ thuộc mốc can thiệp, độ dài lượt và tải CPU. Ước tính chưa tính thời gian chờ khóa mô hình.
- So hai cách theo dõi chi phí. Bảng chính cố định tổng bước môi trường gồm train, phân nhánh, phát lại và validation dùng để lựa chọn. Bảng phụ cố định số bước cập nhật PPO để tách lợi ích của dữ liệu thêm. Ghi riêng chi phí chấm cuối, thời gian và số CPU.
- Nếu dự đoán không hơn entropy hay ngẫu nhiên trên tập giữ riêng, ghi nhận kết quả âm. Vẫn có thể thử cơ chế β(s) ở quy mô nhỏ để kiểm đường chạy. Chưa có lý do ưu tiên huấn luyện hàng triệu bước cho nó.

### 6.1. Chốt mẫu cho mô hình dự đoán ngày 22/12/2026

[Danh sách 100 lượt và các mốc x đã rút](../results/ppo-adaptive/cuc/predictor-splits-v1.csv) bổ sung số lượt cho [giao thức của Cúc](../results/ppo-adaptive/cuc/protocol.json). Đây là các lượt thu dữ liệu để Linh dự đoán trạng thái quan trọng. Ngân sách train và chấm PPO trong `final_eval` giữ nguyên.

| Tập | Lượt gốc | Seed gốc | Phân bổ checkpoint | Seed tiếp diễn mỗi nút | Tối đa trạng thái | Tối đa nhánh |
|---|---:|---|---|---|---:|---:|
| Train (discovery) | 60 | 50000–50059 | B11, C11, C33 mỗi bản 20 lượt | 4301–4305 | 120 | 4.200 |
| Validation | 12 | 60000–60011 | B11, C11, C33 mỗi bản 4 lượt | 4201–4205, bổ sung 4206–4210 | 24 | 1.680 |
| Test (final) | 28 | 70000–70027 | B11, C11, C33, B33 mỗi bản 7 lượt | 4401–4410 | 56 | 3.920 |
| **Tổng** | **100** | | | | **200** | **9.800** |

**Lý do chia mẫu.** Giữ 12 lượt validation đã khóa. Dành 60 lượt cho train để mỗi checkpoint có 20 lượt. 28 lượt còn lại chia đều cho bốn checkpoint test. Tăng số lần lặp ở validation và test để đạt ngưỡng xếp hạng trong giao thức. Với 7 lượt B33, kết quả chuyển giao vẫn mang tính thăm dò.

1. **Hiền** chạy nốt pilot 840 nhánh. Linh thử mã trên 18 trạng thái B11, C11, C33 và giữ riêng 6 trạng thái B22. Tách toàn bộ pilot và 105 nhánh minh họa khỏi 100 lượt mới.
2. **Hiền** lấy lượt theo từng hàng CSV. Mỗi seed gắn với một checkpoint, luân phiên theo thứ tự bảng. Dùng hai mốc thực do `default_rng([prefix_seed, 1])` rút lần lượt trong [400, 1700) và [1700, 2900). Chọn lần đầu x ≥ mốc, ghi `not_reached` nếu không tới và không rút lại. Nếu cùng một bước vượt cả hai mốc thì chỉ tính một trạng thái. Giữ cả lượt trong cùng tập. Nếu trùng ảnh giữa các tập, giữ ảnh ở tập thu trước theo thứ tự train, validation, test và ghi rõ số mẫu bị loại ở tập sau.
3. **Cúc** kiểm tra mỗi bộ có đủ 7 hành động cùng seed. Với validation, lưu riêng kết quả gốc 4201–4205 rồi chạy thêm 4206–4210 cho tất cả trạng thái đủ điều kiện, bất kể điểm. Chỉ xếp hạng khi đủ 10 bộ hợp lệ. Train dùng 5 bộ tạo nhãn thăm dò. Giữ ngưỡng D ≥ 0,5, tương ứng chênh ít nhất 3/5 khi train và 5/10 khi chấm. Báo thêm sai số dự đoán D liên tục vì độ phân giải hai tập khác nhau.
4. **Linh** chỉ chuẩn hóa trên train, chọn mô hình bằng validation rồi khóa trọng số, bộ chuẩn hóa và quy tắc dự đoán. **Chi** kiểm tra kết quả khi tải mô hình. **Cúc** chỉ mở test một lần sau khi khóa, báo riêng 21 lượt từ ba checkpoint đã gặp và 7 lượt B33. Tính khoảng bất định theo lượt gốc. Nếu thiếu lớp hoặc ít mẫu, báo giới hạn và không chọn lại mô hình bằng kết quả test.

## 7. Cách làm việc chung

- **Mã nguồn chung** — Bắt đầu từ commit [961bfbe](https://github.com/studie-e/Mario-and-Peaches/tree/961bfbe). Mỗi người dùng nhánh riêng từ cùng mốc, ví dụ `hien/branching`, `chi/adaptive-ppo`, `cuc/validation`, `linh/predictor`. Chỉ Chi sửa điểm tích hợp trong vòng lặp PPO. Đặt script mới dưới `scripts/` và test dưới `tests/`.
- **Ghép theo thứ tự** — Cúc chốt giao thức → Hiền cung cấp dữ liệu → Linh xuất mô hình đóng băng → Chi tích hợp → Cúc chấm độc lập → Hiền tổng hợp. Trong lúc chờ, dùng dữ liệu giả có đánh dấu để kiểm giao diện. Không đưa dữ liệu giả vào báo cáo kết quả.
- **Dữ liệu chia sẻ** — Gói đi kèm có kế hoạch, [tổng hợp thí nghiệm trước](https://github.com/studie-e/Mario-and-Peaches/blob/961bfbe/docs/tong-hop-thuc-nghiem-va-huong-cai-tien-ppo.md), demo và hai script tái hiện ba tình huống. Các script hiện chỉ kiểm ba ca cố định. Hàm chạy đủ bảy nhánh, predictor và controller là phần cần viết.
- **Môi trường** — Hai script mẫu cần repo và môi trường Python có các phụ thuộc dự án. Trên WSL của Hiền, Torch và SciPy có sẵn. Chưa có scikit-learn, môi trường hiện tại cũng thiếu pip. Dùng Torch cho mô hình tuyến tính và MLP nếu cần. Random Forest cần môi trường cài được scikit-learn. Việc này không chặn tái hiện ba ca.
- **Bảo toàn bài nộp** — Giữ `mario_ppo/evaluate.py`, `best_models/` và checkpoint đã nộp. Đánh giá cuối chỉ dùng chính sách nhìn ảnh. Không dùng luật ép hành động trong bài chấm.

### Cách mở gói bàn giao

Giải nén ZIP, mở `mot-quyet-dinh.html` bằng trình duyệt để xem ngay ba ca. Để tái hiện bằng WSL, đặt hai script Python trong `tmp/pdfs/` của một bản sao repo đã có checkpoint. Chạy từ gốc repo với môi trường Python dự án đã kích hoạt. Script ghi CSV cạnh mã, nên dùng thư mục riêng khi cần giữ bản ghi trước.

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tmp/pdfs/one_decision_42.py
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tmp/pdfs/chi_decisions_42.py
python -m pytest -q tests
```

### Mẫu cập nhật cuối buổi

> **Tên và nhánh** — …
> **Đã chạy** — … trạng thái, … bộ đủ bảy hành động, … seed, … giờ máy.
> **Kết quả đáng nêu** — …
> **Kết quả trái dự đoán hoặc phần chưa chắc** — …
> **File bàn giao, commit và người nhận** — …
> **Việc tiếp theo hoặc vướng mắc** — …

**Câu hỏi chốt khi báo cáo.** Mạng có phát hiện được lúc nên khám phá trên những lượt chưa từng thấy không? Nếu có, khi bỏ toàn bộ hỗ trợ và chỉ cho mạng nhìn ảnh, nó có lấy được nhiều cờ hơn PPO gốc với cùng ngân sách không?
