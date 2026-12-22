# Kiểm chứng PPO tự điều chỉnh · kết quả, giới hạn và phản biện · Cúc

5 slide, khoảng 4 phút 45 giây. Dòng in nghiêng là lời dẫn. Số liệu lấy từ [báo cáo kiểm chứng](../results/ppo-validation/REPORT.md) và
[giao thức đã khóa](../results/ppo-validation/PROTOCOL_SUPPLEMENT.md). Ô **[chờ]** điền khi Kaggle chạy xong.

### 1. Vì sao nghiên cứu trên 4-2? · Cúc · 0:45

4-2 không phải màn nộp bài. Ba checkpoint nộp thuộc 1-1, 1-4 và 2-4. Sàng lọc buổi 5, mỗi mô hình 20 lượt:

| Màn | 2-4 | 7-1 | 4-2 | 8-1 |
|---|---:|---:|---:|---:|
| Số cờ /20 | 18 | 4–5 | 0–1 | 0 |

| Vì sao chọn 4-2 | Số liệu |
|---|---|
| Có một cái bẫy đo được: đi xa hơn lại thua | 56/100 lượt của bản Chi 1M kẹt ở dải warp x 3.518–3.569, xa hơn điểm lấy cờ x 3.161. Các lượt kẹt chiếm 87,3% số bước chấm |
| Có cả thắng lẫn thua để so | Chín checkpoint đạt từ 0 đến 58 cờ /60. Cùng cấu hình C: seed 11 được 58, seed 33 được 0 |
| Phải học thật, không chuyển giao được | Dùng thẳng checkpoint 1-1 và 1-4: 0/20, x cuối chỉ khoảng 220 |

*Nhóm chọn 4-2 chính vì PPO thất bại ở đây theo cách giải thích được. Thưởng theo tiến độ x trả điểm cho đúng đường thua. Ở 1-1, mô hình thắng
100/100 nên đổi nút nào cũng thắng, không có gì để đo. Ở 8-1, thua hết nên cũng không có gì để so. Cái giá là 4-2 học chậm: cờ đầu tiên chỉ xuất
hiện sau 200 nghìn đến 500 nghìn bước train. Vì vậy các phép thử ngắn ở slide sau đều ít cờ.*

### 2. Nước đi từng cứu Mario, thử lại 30 lần thì sao? · Cúc · 1:00

Lượt 21 của Chi, bước 242. Ép từng nút rồi để mạng chơi tiếp, mỗi nút 30 seed.

| | Thả nút | Phải | Phải+A | Phải+B | Phải+A+B | A | Trái |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mạng chọn | **92,5%** | 0,04% | 0,01% | 0,32% | 6,3% | 0,81% | 0,02% |
| Lấy cờ | **0/30** | 0/30 | 9/30 | 0/30 | 9/30 | 9/30 | 0/30 |

Hình: [bảy hành động ở lượt 21](../results/ppo-validation/chi21/Chi-21-actions.png)

*Ba nút có A cùng thắng 9/30, bốn nút không có A đều thua cả 30 lần. Nút gốc thắng 9 cặp seed mà phải+B thua, không có cặp ngược lại, p = 0,004.
Vậy chênh lệch là thật. Nhưng nút tốt nhất cũng chỉ thắng 30%, D = 0,30, dưới ngưỡng 0,5 nhóm khóa trước, nên theo nhãn chính đây không phải
trạng thái quan trọng. Đáng chú ý là mạng dồn 92,5% cho thả nút, nút chắc chắn thua. Lượt gốc thắng nhờ rút trúng nút chỉ có xác suất 6,3%.*

### 3. Đoán trước được lúc nào nút bấm quan trọng không? · Cúc · 1:15

100 lượt mới rút ngẫu nhiên theo bảng khóa trước, 9.450 nhánh. Linh khóa mô hình trước, Cúc mở nhãn test **một lần** sau đó.

| Tập độc lập | Trạng thái quan trọng | Đoán hằng | Entropy thấp | MLP của Linh |
|---|---:|---:|---:|---:|
| Test, 28 lượt | 6/55 | 0,11 | **0,38** | 0,29 |
| A11, checkpoint mới | 8/22 | 0,36 | **0,61** | 0,37 |
| A33, checkpoint mới | 5/24 | 0,21 | **0,50** | 0,38 |

Chỉ số là PR-AUC: 1 là xếp mọi trạng thái quan trọng lên đầu, đoán hằng bằng tỷ lệ trạng thái quan trọng.

*MLP hơn đoán hằng ở test và A33, ngang ở A11, nhưng cả ba lần đều thua một quy tắc không cần học: ưu tiên chỗ mạng đang rất chắc chắn. Từng bảng riêng có khoảng tin cậy
chứa 0, nên nhóm không nói MLP vô dụng, chỉ nói chưa có bằng chứng nó hơn entropy. Ở validation MLP được 0,57, sang test còn 0,29, vì validation
đã được dùng để chọn mô hình.*

### 4. Tìm lr và β: random search và Bayesian Optimization · Cúc · 1:00

Mỗi cách 10 lượt × 602.112 bước, dùng chung 5 điểm khởi đầu và cùng seed train theo cặp. Mục tiêu: số cờ trên 40 lượt validation.

| | Tốt nhất khi tìm | Cấu hình chọn | Chấm cuối, seed train 201 / 202 / 203 |
|---|---:|---|---|
| Mốc B11 | 1/40 | lr 2,5 × 10⁻⁴, β 0,010 | **[chờ]** |
| Random search | 27/40 | lr 3,9 × 10⁻⁴, β 0,0042 | **[chờ]** |
| Bayesian Optimization | **[chờ]** | **[chờ]** | **[chờ]** |

*Bốn trong năm điểm khởi đầu chỉ được 0–1 cờ, random search tìm được 27/40. Nhưng mỗi lượt chỉ có một seed train, và điểm cao nhất được chọn ra
luôn thiên cao. Vì vậy cả ba cấu hình được train lại từ đầu trên ba seed train mới, cùng 1.003.520 bước, chấm trên seed chưa dùng.*

### 5. Điều nào đã chắc, điều nào chưa? · Cúc · 0:45

| Đã kiểm | Chưa kết luận |
|---|---|
| Hai mã viết riêng trùng 35/35 nhánh, chạy lại trên máy khác trùng 84/84 | Có cách nào đoán trạng thái quan trọng tốt hơn entropy |
| Dữ liệu 100 lượt khớp bảng khóa trước, nhãn tính lại trùng 100% | MLP có chuyển sang checkpoint chưa gặp được không: B33 mới có 7 lượt |
| Test mở một lần, sau khi mô hình đã khóa | Cấu hình tìm được có hơn mốc trên seed mới không: **[chờ]** |
| Cách chấm vòng 3 của Chi khóa trước khi có kết quả | β(s) có hơn β cố định và β xáo không: **không** — cả năm nhánh 0/180 ở validation 8201–8203 và 0/180 ở holdout 9001–9003 |

*Mọi tỷ lệ thắng đều kèm mẫu số. Những kết quả bất lợi, như D = 0,30 ở Chi-21 hay MLP thua entropy, được giữ nguyên trong báo cáo.*

## Phản biện

### Có chọn ca đẹp không?

**Ba ca minh họa thì có, và nhóm nói rõ.** B11-01, Chi-02, Chi-21 được chọn sau khi xem phát lại, nên chỉ dùng để đặt câu hỏi, không nằm trong
train, validation hay test. Mọi con số đánh giá lấy từ 100 lượt mới. Lượt và mốc x được rút bằng seed cố định trong một bảng có mã băm khóa trước
khi chạy. Mốc nào Mario không tới được thì ghi vào `excluded.csv` (7 mốc), không rút mốc khác thay. Test chỉ mở một lần, sau khi mô hình đã khóa.

### Cải thiện có phải vì dùng thêm bước mô phỏng không?

**Ở vòng chấm cuối, ba nhánh có cùng số bước, nên so sánh đó không lợi về bước mô phỏng.** Nhưng hai nhánh tìm kiếm đã tốn thêm khoảng 6 triệu bước
để chọn cấu hình. Nếu chúng thắng mốc B11, nhóm báo kèm chi phí này. Random search và Bayesian Optimization có cùng ngân sách, nên so hai cách
tìm với nhau là công bằng. Với predictor, nhãn test tốn 3,58 triệu bước cho 55 trạng thái. Predictor chỉ đáng dùng nếu thay được chi phí này.

| Khoản | Mốc B11 | Random search | Bayesian Optimization |
|---|---:|---:|---:|
| Train khi tìm cấu hình | 0 | 6.021.120 | 6.021.120 |
| Train chấm cuối, mỗi seed train | 1.003.520 | 1.003.520 | 1.003.520 |

### Câu hỏi có thể gặp thêm

| Câu hỏi | Trả lời |
|---|---|
| Vì sao chỉ mở test một lần? | Mở nhiều lần thì sẽ vô tình chọn mô hình theo test, và test thành validation thứ hai. Mã ghi dấu đã mở và từ chối chấm lại. |
| Vì sao điểm MLP giảm từ 0,57 xuống 0,29? | Linh chọn MLP vì nó cao nhất ở validation. Điểm cao nhất trong nhiều lựa chọn luôn thiên cao. Test mới cho số khách quan. |
| Vì sao chọn ngưỡng D ≥ 0,5? | Khóa trước khi mở test. Với 10 seed, D ≥ 0,5 nghĩa là nút tốt nhất thắng hơn nút tệ nhất ít nhất 5 lần. D_cv được báo kèm như chỉ số phụ. |
| D lớn có nghĩa là mạng đang chọn sai? | Chưa chắc. Hiền phân tích validation: cả 6 trạng thái có D ≥ 0,5 đều có R dưới 0,0017, tức mạng đã tránh nút tệ. D đo rủi ro nếu chọn sai, R đo phần còn có thể cải thiện. |
| Vì sao entropy thấp lại đoán tốt? | Đây là quan sát, chưa phải giải thích. Một khả năng là chỗ mạng rất chắc chắn thường là chỗ một nút sai sẽ phải trả giá. Cần thử trên tập mới. |
| Đã tìm tham số rồi, sao đa số vẫn ít cờ? | Chủ yếu vì ngân sách ngắn. Mỗi lượt tìm chỉ train 602.112 bước, dừng đúng lúc mô hình bắt đầu học. Lượt tốt nhất có tỷ lệ cờ khi train 14% ở bước 450k, lên 55% ở bước 602k. Cấu hình mặc định chỉ được 1/40 ở 602k, trong khi cùng nhóm B ở 1M đạt 56/60 và 40/60 với hai trên ba seed. Mỗi điểm thử chỉ có một seed, và số cờ theo seed dao động từ 0 đến 58 /60. Random search vẫn tìm được 27/40 so với 1/40 của mốc, nên việc tìm có tác dụng. |
| Có thử đổi thưởng cờ không? | Có, thưởng 5 và 30 so với 10, cùng seed train, 602.112 bước: 0/40, 0/40 so với 1/40. Nhưng phép thử không đo được gì: cả ba chỉ lấy cờ một lần khi train, cùng ở bước 468.784, và trước đó ba lượt trùng nhau hoàn toàn vì chưa nhận thưởng cờ lần nào. Khoảng 70% lượt train cuối kẹt ở bẫy warp. Ở 4-2 vấn đề là hiếm khi tới cờ, không phải thưởng cờ to hay nhỏ. |
| Vì sao vòng 3 của Chi cả năm nhánh đều 0/180? | Mọi nhánh bắt đầu từ trọng số 1-4, chưa từng chơi 4-2, và chỉ train 8.192 bước, tức hai lần cập nhật. Cờ đầu tiên ở các lượt tìm tham số sớm nhất cũng đến ở bước 188k. Kết quả 0 là do thiết kế quá ngắn, không cho biết β nào tốt hơn. |
| Ba seed train ở vòng cuối có đủ không? | Đủ để thấy chiều chênh lệch, chưa đủ để nói có ý nghĩa thống kê. Với ba cặp, p hai phía nhỏ nhất là 0,25. Nhóm báo từng cặp. |
| Seed 9001–9003 dùng cho cả hai thí nghiệm có sao không? | Không. Cả hai đều chỉ dùng chúng để chấm, không dùng để chọn cấu hình hay checkpoint. |
| β(s) có tốt hơn β cố định không? | **Không thấy hơn.** β(s), β cố định 0,01 và β xáo đều 0/180 trên cả hai bộ seed (8201–8203 và holdout 9001–9003). Chưa có bằng chứng β(s) tốt hơn, nên cũng chưa nói được là nhờ gắn β đúng trạng thái. |
