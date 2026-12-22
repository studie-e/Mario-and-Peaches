# Dạy Mario vượt màn, rồi thử dạy PPO tự điều chỉnh cách học

**13 slide · 10 phút gồm 30 giây demo · theo báo cáo nộp tại commit e5dbdfe.** Phần “Trên màn hình” có thể dán vào PowerPoint hoặc Canva. Phần “Lời dẫn” dành cho người nói. [Báo cáo 8 trang](../nop-bai/bao-cao.pdf) · [Đề bài](../debai.md)

## Phần I · Dạy Mario chơi từ điểm ảnh

### 1. Mario đã học chọn nút. PPO có thể học lúc nào nên khám phá? · 0:25

**Trên màn hình**

Dạy Mario vượt màn bằng PPO  
*Từ chính sách học bằng ảnh đến phép thử tự điều chỉnh hệ số khám phá*

**Lời dẫn:** “Thầy sẽ thấy Mario vượt lâu đài trong phần demo. Nhưng một lần nhảy thành công có thể do mạng đã học đúng, cũng có thể do nó tình cờ bấm trúng nút. Nhóm em bắt đầu bằng việc dạy Mario chơi, rồi tìm cách phân biệt hai khả năng ấy.”

**Hình:** Một khung hình thật của Mario ngay trước cú nhảy, lấy từ video nhóm nộp.

### 2. Ba câu hỏi dẫn đường · 0:20

**Trên màn hình**

1. Mario học từ ảnh và vượt ba màn bằng cách nào?
2. Khi Mario thất bại, làm sao biết quyết định nào có ảnh hưởng?
3. Dùng thông tin ấy để điều chỉnh PPO có giúp Mario thắng nhiều hơn?

**Lời dẫn:** “Mỗi câu hỏi cần một phép đo riêng. Ta sẽ bắt đầu bằng số cờ, xem lại một quyết định cụ thể, rồi quay lại với số cờ để chấm ý tưởng mới.”

### 3. Một vòng học của Mario · 0:55

**Trên màn hình**

Bốn ảnh xám 84 × 84 → CNN → **actor** chọn 1 trong 7 nút; **critic** ước lượng phần thưởng tương lai.

- Nhóm viết wrapper xử lý ảnh và quy đổi 5 thành phần thưởng thành một số.
- GAE ước lượng hành động vừa chọn tốt hơn hay kém hơn dự kiến. PPO dùng tín hiệu đó để cập nhật xác suất hành động, với mục tiêu có ngưỡng clip.
- **44/44 test** trong bảy tệp kiểm tra cài đặt của báo cáo.

**Lời dẫn:** “Một chi tiết dễ làm sai là lúc trò chơi reset. Nếu Mario chết thì phần tương lai bằng 0. Nếu chỉ bị cắt lượt thì vẫn phải dùng critic để ước lượng tương lai từ ảnh cuối trước reset. Dùng nhầm ảnh đầu của lượt sau sẽ khiến Mario học từ kết quả của một ván khác.”

**Hình:** Vẽ sơ đồ actor–critic ở trên; dùng hai mũi tên cuối cho hai đầu ra. [Mã GAE và PPO](../mario_ppo/ppo.py)

### 4. Ba checkpoint có vượt bài chấm của thầy? · 0:55

**Trên màn hình**

| Chuỗi chuyển giao | Theo đề: 20 lượt, seed 2026 | Chấm thêm: 100 lượt, seed 2026 | Seed mới 7: 20 lượt |
|---|---:|---:|---:|
| 1-1 · màn bắt buộc | 20/20 | 100/100 | 18/20 |
| 1-4 · màn chọn trong danh sách | 20/20 | 100/100 | 20/20 |
| 2-4 · màn ngoài danh sách | 20/20 | 98/100 | 20/20 |

Ngưỡng theo đề **16/20**. Mỗi checkpoint được chọn ở **3.002.368 bước** của màn tương ứng.

**Lời dẫn và demo:** “Mũi tên 1-1 → 1-4 → 2-4 là đường đi của trọng số. Khi chấm, các mẹo thưởng trong train đã tắt.” Chiếu **30 giây cuối video 2-4**, dừng ở lúc Mario chạm rìu. Chỉ vào cột đầu để phân biệt điểm chính thức với phép kiểm tra bổ sung. [Video nhóm nộp](../nop-bai/danh-gia/2-4.mp4)

### 5. Học nhanh và chơi tốt cuối kỳ là hai phép đo khác nhau · 0:50

**Trên màn hình**

- **Đổi γ trên 1-1.** Hai giá trị, mỗi giá trị hai seed train. γ = 0,90 đạt mốc 80% trong train sớm hơn; một lượt γ = 0,99 có resume nên đường học quanh điểm nối cần đọc thận trọng.
- **Đổi điểm xuất phát trên 1-4.** Trong hai cặp cùng ngân sách, khởi tạo từ 1-1 giúp đạt x ≥ 2.000 sớm hơn **49–95 nghìn bước**. Tỷ lệ thắng cuối chưa tăng rõ.

**Lời dẫn:** “Nếu hỏi chuyển giao tiết kiệm được gì, câu trả lời rõ nhất là thời gian Mario học để đi sâu vào lâu đài. Hai chính sách vẫn có thể về đích với điểm gần nhau. Vì thế chúng em lưu cả đường học lẫn checkpoint cuối.”

**Hình:** Lấy một ô đường học cờ theo bước, gắn nhãn trực tiếp hai đường; ghi rõ cửa sổ train. [Hình so sánh γ](../figures/bao-cao/gamma-rut-gon.png)

## Phần II · Từ một thất bại đến giả thuyết về khám phá

### 6. Ở màn 4-2, Mario đi xa hơn cờ mà vẫn thua · 0:50

**Trên màn hình**

**x ≈ 3.161:** đích trên đường thắng.  
**x = 3.518–3.569:** vùng warp nơi **56/100 lượt** của một checkpoint kết thúc.

Cùng điểm xuất phát, ngân sách và bộ seed, nhóm thử ba cách cộng thưởng tiến độ:

| A · Giữ thưởng cơ sở | B · Thêm thưởng khi lập kỷ lục x | C · Như B, ngừng cộng sau x = 3.161 |
|---:|---:|---:|
| 90/180 cờ | 97/180 cờ | 112/180 cờ |

**Lời dẫn:** “C cao nhất khi cộng các lượt, nhưng tác động đổi chiều theo seed train và Mario vẫn có thể mắc warp. Nhìn x cuối cho biết nó mắc ở đâu. Muốn biết một nút bấm có cứu được nó hay không, nhóm phải quay lại đúng trạng thái ấy.”

**Hình:** Trục ngang đánh dấu đích và vùng warp; chú thích **56/100** thuộc checkpoint thăm dò riêng, còn A/B/C là thí nghiệm đối chứng.

### 7. Quay lại đúng một khung hình và đổi nút bấm · 0:55

**Trên màn hình**

Lượt 21, bước 242. Chính sách dành **92,5%** xác suất cho *thả nút*.

| Nút ép tại bước 242 | Số lần lấy cờ khi để Mario tự chơi tiếp |
|---|---:|
| Thả nút | 0/30 |
| Phải + nhảy | 9/30 |
| Phải + nhảy + chạy | 9/30 |
| Nhảy | 9/30 |

**Lời dẫn:** “Trong video gốc, Mario đã nhảy và thắng. Nhưng nếu phát lại cùng trạng thái, lựa chọn nó ưa nhất lại thua cả 30 lần. Nhóm ép đủ bảy hành động, dùng cùng 30 seed tiếp diễn cho mỗi hành động. Nhờ vậy, chúng em đo được tác động của việc đổi đúng một nút.”

**Hình:** Dùng biểu đồ bảy hành động thay cho bảng nếu đủ không gian. [Biểu đồ gốc](../results/ppo-validation/chi21/Chi-21-actions.png)

### 8. Từ dữ liệu bảy nhánh đến tham số β(s) · 0:55

**Trên màn hình**

**Hiền** thu 9.450 nhánh từ 100 lượt gốc ở Wave 1 → **Linh** học điểm quan trọng u(s) từ 512 đặc trưng ảnh → **Chi** đưa điểm vào PPO → **Cúc** chấm trên dữ liệu giữ riêng.

- Nhãn quan trọng khi tỷ lệ thắng của nút tốt nhất và kém nhất lệch ít nhất 50 điểm phần trăm.
- Nhóm chọn **β(s) = 0,003 + 0,027 × u(s)**. Điểm cao → tăng trọng số entropy khi cập nhật PPO.

**Lời dẫn:** “Ở ví dụ trước, chênh lệch là 30 điểm phần trăm, nên ca gây chú ý ấy vẫn dưới ngưỡng nhóm đã khóa. Mạng học xem quyết định quan trọng đến đâu. Việc tăng khám phá ở những chỗ đó là giả thuyết do nhóm đặt ra, và hai slide sau sẽ kiểm tra từng mắt xích.” [Code điều chỉnh β theo từng mẫu](../mario_ppo/ppo_adaptive.py)

## Phần III · Tham số học được có giúp Mario chơi tốt hơn?

### 9. Mạng có nhận ra đúng lúc lựa chọn nút quan trọng? · 0:45

**Trên màn hình**

Trên **92 trạng thái** giữ riêng, có **17** trạng thái quan trọng. PR-AUC càng cao thì cách xếp hạng càng ưu tiên đúng các trạng thái này.

| Cách xếp hạng | PR-AUC |
|---|---:|
| Mạng học từ 116 trạng thái | 0,284 |
| Mạng học từ 226 trạng thái | 0,250 |
| Ưu tiên lúc chính sách tự tin nhất (entropy thấp) | **0,381** |

**Hình để đưa vào slide:** [Biểu đồ PR-AUC kèm khoảng bất định 95%](../figures/slide-09-prauc.png). Có thể dùng hình thay cho bảng trên khi dựng slide.

**Lời dẫn:** “Quy tắc đơn giản nhất có điểm cao nhất trên tập này. Khi thêm dữ liệu, hiệu mới trừ cũ là −0,035, nhưng khoảng 95% chạy từ −0,163 đến +0,055. Chúng em chưa xác định được thêm dữ liệu giúp hay hại. Thước đo cuối cùng vẫn là Mario lấy được bao nhiêu cờ.” [Kết quả chấm mù](../results/ppo-validation/holdout2/RESULTS.md)

### 10. Đưa β(s) vào PPO: đổi cách chấm, thứ hạng đảo chiều · 1:00

**Trên màn hình**

Từ checkpoint C11 đã biết chơi 4-2; ba seed train, mỗi cấu hình thêm 8.192 bước.

| Cách chấm cùng các checkpoint | β cố định | β(s) theo ảnh | β xáo giữa các trạng thái |
|---|---:|---:|---:|
| Validation ban đầu | **27/60** | 19/60 | 17/60 |
| Đặt lại seed lấy mẫu đầu mỗi lượt | 21/60 | **28/60** | 23/60 |

**Lời dẫn:** “Đối chứng xáo giúp hỏi liệu gán β đúng trạng thái có ích không. Sau khi xem bảng đầu, nhóm giữ nguyên trọng số rồi thử đặt lại seed lấy mẫu ở đầu mỗi lượt. Thứ hạng đảo chiều dù không train thêm. Hàng hai là kiểm tra độ nhạy sau thí nghiệm. Hơn nữa, β thích ứng trung bình chỉ khoảng 0,0069, trong khi mốc cố định là 0,01. Vì vậy nhóm chưa có bằng chứng về lợi ích ổn định.” [Hai cách chấm](../results/ppo-adaptive/hien-v2/wave2/results/README.md)

### 11. Khi mọi cấu hình đều bằng điểm, phép thử nói được gì? · 0:40

**Trên màn hình**

| Thử nghiệm | Kết quả quan sát | Điều rút ra |
|---|---|---|
| Pilot chọn β bằng UCB/PBT và các đối chứng | 28 lượt kiểm đều có tỷ lệ cờ 1,0 | Bộ validation quá dễ để chọn β |
| Năm cấu hình chuyển từ 1-4 sang 4-2 | Mỗi cấu hình **0/180** trên holdout | Với 8.192 bước, phép thử quá ngắn để phân biệt |

**Lời dẫn:** “Trong lần chuyển từ 1-4, ngân sách chỉ cho hai đợt cập nhật theo rollout. Chạy thêm nhiều lượt chấm trên một chính sách chưa lấy được cờ vẫn có thể chỉ cho thêm số 0. Điểm xuất phát cần đủ khó để còn chỗ cải thiện, nhưng cũng phải có cả thắng lẫn thua.” [Pilot](../results/ppo-adaptive/REPORT.md) · [Holdout PPO](../results/ppo-validation/round3-holdout/RESULTS.md)

### 12. Còn nếu tự động tìm một bộ tham số dùng cho cả lượt? · 0:50

**Trên màn hình**

Cúc tìm đồng thời **tốc độ học và β cố định** bằng random search.

| Giai đoạn | Cấu hình mốc | Cấu hình random được chọn |
|---|---:|---:|
| Vòng chọn trên validation | 1/40 | **27/40** |
| Train lại trên ba seed mới, chấm cuối | **109/180** | 59/180 |

**Lời dẫn:** “Nếu dừng ở vòng chọn, nhóm sẽ kể một câu chuyện thành công. Train lại trên seed mới cho một câu chuyện khác: phần lớn chênh lệch đến từ seed 201; ở seed 202 cả hai cùng thua. Ba seed chưa đủ kết luận random search luôn kém. Kết quả cho thấy vì sao bước chọn tham số và bước xác nhận phải tách nhau.” [Kết quả theo từng seed](../results/ppo-validation/bayes/RESULTS.md)

### 13. Nhóm đã trả lời được gì? · 0:40

**Trên màn hình**

- **Đã làm được:** tự cài PPO, tái sử dụng trọng số qua ba màn, đạt **20/20** ở cả ba checkpoint theo đề.
- **Đã đo được:** đổi một nút tại cùng trạng thái có thể thay đổi xác suất lấy cờ.
- **Còn mở:** khi nào PPO nên tăng khám phá, và khi nào nên củng cố hành động tốt đã biết?

**Lời chốt:** “Một trạng thái mà nút bấm rất quan trọng chưa chắc là nơi PPO nên khám phá nhiều hơn. Đó là điều nhóm chỉ thấy được sau khi vừa đo từng quyết định, vừa đưa tín hiệu ấy trở lại PPO và đếm cờ. Lượt thử tiếp theo nên dùng một checkpoint có cả thắng lẫn thua, giữ cùng ngân sách và so thêm với β cố định bằng đúng β trung bình của nhánh thích ứng.”

## Chia người nói

- **Hiền:** slide 1–4, mở bài, giải thích pipeline và chạy demo.
- **Cúc:** slide 5–6, hai đối chứng chuyển giao và phần thưởng.
- **Linh:** slide 7–9, dữ liệu phân nhánh, mạng dự đoán và chấm mù.
- **Chi:** slide 10–13, kết quả PPO, độ nhạy với seed, tìm tham số và kết luận.

Nếu thầy hỏi về chi phí, một rollout với 16 môi trường × 256 bước cho 4.096 mẫu mới. Với 4 epoch và 8 minibatch mỗi epoch, PPO thực hiện 32 lần cập nhật minibatch. Chi phí tạo nhãn cho S trạng thái, 7 hành động và K seed tiếp diễn là 7KS lượt mô phỏng, còn phải tính thêm phần phát lại tiền tố. [Báo cáo và cấu hình nhóm nộp](../nop-bai/bao-cao.pdf)
