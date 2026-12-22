# Kiểm chứng PPO tự điều chỉnh · kết quả, giới hạn và phản biện · Cúc

4 slide, khoảng 4 phút. Dòng in nghiêng là lời dẫn. Số liệu lấy từ [báo cáo kiểm chứng](../results/ppo-validation/REPORT.md) và
[giao thức đã khóa](../results/ppo-validation/PROTOCOL_SUPPLEMENT.md). Ô **[chờ]** điền khi Kaggle chạy xong.

### 1. Nước đi từng cứu Mario, thử lại 30 lần thì sao? · Cúc · 1:00

Lượt 21 của Chi, bước 242. Ép từng nút rồi để mạng chơi tiếp, mỗi nút 30 seed.

| | Thả nút | Phải | Phải+A | Phải+B | Phải+A+B | A | Trái |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mạng chọn | **92,5%** | 0,04% | 0,01% | 0,32% | 6,3% | 0,81% | 0,02% |
| Lấy cờ | **0/30** | 0/30 | 9/30 | 0/30 | 9/30 | 9/30 | 0/30 |

Hình: [bảy hành động ở lượt 21](../results/ppo-validation/chi21/Chi-21-actions.png)

*Ba nút có A cùng thắng 9/30, bốn nút không có A đều thua cả 30 lần. Nút gốc thắng 9 cặp seed mà phải+B thua, không có cặp ngược lại, p = 0,004.
Vậy chênh lệch là thật. Nhưng nút tốt nhất cũng chỉ thắng 30%, D = 0,30, dưới ngưỡng 0,5 nhóm khóa trước, nên theo nhãn chính đây không phải
trạng thái quan trọng. Đáng chú ý là mạng dồn 92,5% cho thả nút, nút chắc chắn thua. Lượt gốc thắng nhờ rút trúng nút chỉ có xác suất 6,3%.*

### 2. Đoán trước được lúc nào nút bấm quan trọng không? · Cúc · 1:15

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

### 3. Tìm lr và β: random search và Bayesian Optimization · Cúc · 1:00

Mỗi cách 10 lượt × 602.112 bước, dùng chung 5 điểm khởi đầu và cùng seed train theo cặp. Mục tiêu: số cờ trên 40 lượt validation.

| | Tốt nhất khi tìm | Cấu hình chọn | Chấm cuối, seed train 201 / 202 / 203 |
|---|---:|---|---|
| Mốc B11 | 1/40 | lr 2,5 × 10⁻⁴, β 0,010 | **[chờ]** |
| Random search | 27/40 | lr 3,9 × 10⁻⁴, β 0,0042 | **[chờ]** |
| Bayesian Optimization | **[chờ]** | **[chờ]** | **[chờ]** |

*Bốn trong năm điểm khởi đầu chỉ được 0–1 cờ, random search tìm được 27/40. Nhưng mỗi lượt chỉ có một seed train, và điểm cao nhất được chọn ra
luôn thiên cao. Vì vậy cả ba cấu hình được train lại từ đầu trên ba seed train mới, cùng 1.003.520 bước, chấm trên seed chưa dùng.*

### 4. Điều nào đã chắc, điều nào chưa? · Cúc · 0:45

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
| Ba seed train ở vòng cuối có đủ không? | Đủ để thấy chiều chênh lệch, chưa đủ để nói có ý nghĩa thống kê. Với ba cặp, p hai phía nhỏ nhất là 0,25. Nhóm báo từng cặp. |
| Seed 9001–9003 dùng cho cả hai thí nghiệm có sao không? | Không. Cả hai đều chỉ dùng chúng để chấm, không dùng để chọn cấu hình hay checkpoint. |
| β(s) có tốt hơn β cố định không? | **Không thấy hơn.** β(s), β cố định 0,01 và β xáo đều 0/180 trên cả hai bộ seed (8201–8203 và holdout 9001–9003). Chưa có bằng chứng β(s) tốt hơn, nên cũng chưa nói được là nhờ gắn β đúng trạng thái. |
