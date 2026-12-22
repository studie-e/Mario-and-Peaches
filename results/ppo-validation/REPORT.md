# Kiểm chứng phân nhánh bảy hành động trên 4-2 · Báo cáo của Cúc

Giao thức khóa trong `protocol.json` trước khi mở nhánh nào. Người chạy: Hiền (105 nhánh, ba ca) và Cúc (ca Chi-21: 84 nhánh trên laptop, rồi đủ 210 nhánh trên Kaggle).

## 1. Dữ liệu đã nhận và đã kiểm

| Bộ | Trạng thái | Seed tiếp diễn | Nhánh | Bộ đủ bảy hành động | Hàng bị loại | Bước môi trường của nhánh |
|---|---:|---:|---:|---:|---:|---:|
| `branches.csv` (Hiền) | 3 | 4101–4105 | 105 | 15/15 | 0 | 94.384, cộng 23.660 bước phát lại |
| `chi21_12_seeds.csv` (Cúc) | 1 | 12 trong 30 seed đã khóa | 84 | 12/12 | 0 | 92.721, cộng 2.892 bước phát lại |
| `chi21/` (Cúc, Kaggle) | 1 | 4101–4130 | 210 | 30/30 | 0 | 244.971, cộng 7.230 bước phát lại |

- Ba lượt đối chứng khớp bản ghi gốc về số bước, x cuối, cờ và hành động mạng đề xuất.
- Hai người viết mã riêng. Trên 35 nhánh chung của Chi-21, cờ, x cuối và số bước trùng 35/35.
- q, D, R của Hiền tính lại từ dữ liệu thô, lệch dưới 2 × 10⁻⁷.
- Bản 30 seed chạy lại 12 seed cũ ở máy khác: 84/84 nhánh trùng cờ, x cuối, số bước, lý do dừng và mã băm ảnh. `metrics.csv` tính lại từ
  `branches.csv` trùng mọi cột.

## 2. Số lần lấy cờ, năm seed

| Ca | Thả nút | Phải | Phải+A | Phải+B | Phải+A+B | A | Trái | H | D | R cắm thẳng | R bỏ từng seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B11-01, bước 189 | 0/5 | 1/5 | 0/5 | 1/5 | 0/5 | 0/5 | 1/5 | 0,791 | 0,20 | 0,20 | 0,00 |
| Chi-02, bước 248 | 1/5 | 1/5 | 0/5 | 1/5 | 0/5 | 0/5 | 0/5 | 0,081 | 0,20 | 0,20 | 0,09 |
| Chi-21, bước 242 | 0/5 | 0/5 | 1/5 | 0/5 | 1/5 | 1/5 | 0/5 | 0,309 | 0,20 | 0,19 | 0,07 |

Khoảng Wilson 95% của 0/5 là 0–43%, của 1/5 là 4–62%. **Chưa xếp hạng được hành động nào.** D có khoảng bootstrap 0–0,6 ở cả ba ca.

## 3. Điều lặp lại rõ hơn số cờ: đường đi

Số nhánh hết giờ, x cuối đều trong khoảng 3.534–3.569 (vùng warp):

| Ca | Ba hành động có A | Bốn hành động không có A |
|---|---:|---:|
| B11-01 | 12/15 | 0/20 |
| Chi-02 | 15/15 | 0/20 |
| Chi-21 | 3/15 | 20/20 |

Một quyết định gần như định đoạt Mario vào warp hay không, và chiều tác động đảo lại ở Chi-21. Tránh được warp chưa phải là thắng: nhiều lượt
chết sau đó, thường ở x khoảng 2.650–2.870.

Bảng này được lập **sau khi xem dữ liệu**, trên ba ca đã chọn. Các hành động cùng nhóm thường cho kết quả giống hệt nhau với cùng seed, nên 15 hay 20
nhánh không phải 15 hay 20 mẫu độc lập. Đây là giả thuyết để kiểm trên lượt mới.

## 4. Chi-21, đủ 30 seed

| Thả nút | Phải | Phải+A | Phải+B | Phải+A+B | A | Trái | H | D | R cắm thẳng | R tách nhóm seed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0/30 | 0/30 | 9/30 | 0/30 | 9/30 | 9/30 | 0/30 | 0,309 | 0,30 (0,13–0,47) | 0,28 (0,12–0,43) | 0,28 (0,09–0,46) |

Khoảng Wilson 95% của 9/30 là 17–48%, của 0/30 là 0–11%. Ngoặc là khoảng bootstrap 95%. R tách nhóm seed: chọn hành động tốt nhất trên 10 seed, đo
trên 20 seed còn lại.

- Ba hành động có A cùng 9/30, bốn hành động không có A cùng 0/30. Bảy hành động không như nhau, p = 5 × 10⁻⁵.
- So hành động gốc (phải+A+B) với phải+B: 9 cặp chỉ hành động gốc thắng, 0 cặp ngược lại, McNemar chính xác p = 0,0039. Với 12 seed, p là 0,125.
- D = 0,30, dưới ngưỡng 0,5, nên theo nhãn chính Chi-21 **không** là trạng thái quan trọng. Chênh lệch có thật, nhưng hành động tốt nhất chỉ thắng 30%.
- Tại bước này mạng dành 92,5% cho **thả nút**, hành động thua 30/30. Mất mát so với chọn đúng là R = 0,28. Lượt gốc thắng nhờ rút trúng
  hành động có xác suất 6,3%.
- 210 nhánh dừng vì: hết giờ 135, chết 48, lấy cờ 27.

## 5. Tìm lr và β, 10 lượt đầu

Mỗi lượt train 602.112 bước từ trọng số 1-4, rồi chấm 20 lượt trên mỗi seed validation 8101 và 8102. Cấu hình, seed train, số bước, checkpoint
và số cờ của cả 10 lượt khớp `protocol.json` và các tệp chấm. Bảng đủ ở `bayes/RESULTS.md`, hình Chi-21 30 seed ở `chi21/Chi-21-actions.png`.

| Lượt | seed train | lr | β | Cờ 8101 | Cờ 8102 | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| init-0, mốc B11 | 1000 | 2,5 × 10⁻⁴ | 0,0100 | 1/20 | 0/20 | 1/40 |
| init-1 | 1001 | 8,8 × 10⁻⁵ | 0,0056 | 0/20 | 0/20 | 0/40 |
| init-2 | 1002 | 6,5 × 10⁻⁵ | 0,0212 | 0/20 | 0/20 | 0/40 |
| init-3 | 1003 | 2,7 × 10⁻⁴ | 0,0044 | 0/20 | 0/20 | 0/40 |
| init-4 | 1004 | 2,6 × 10⁻⁴ | 0,0220 | 2/20 | 0/20 | 2/40 |
| random-0 | 1005 | 3,9 × 10⁻⁴ | 0,0042 | 12/20 | 15/20 | 27/40 |
| random-1 | 1006 | 1,9 × 10⁻⁴ | 0,0040 | 0/20 | 0/20 | 0/40 |
| random-2 | 1007 | 1,1 × 10⁻⁴ | 0,0099 | 1/20 | 5/20 | 6/40 |
| random-3 | 1008 | 3,7 × 10⁻⁴ | 0,0065 | 6/20 | 12/20 | 18/40 |
| random-4 | 1009 | 2,3 × 10⁻⁴ | 0,0102 | 3/20 | 5/20 | 8/40 |

- Nhánh random đã đủ 10 lượt. Nhánh Bayesian Optimization còn 5 lượt do Gaussian Process đề xuất (đợt 2).
- Hai lượt cao nhất đều có lr gần 4 × 10⁻⁴. Mỗi lượt chỉ có một seed train. init-3 có β gần bằng random-0, lr thấp hơn khoảng 30%, mà được 0/40.
  Vì vậy chưa tách được tác động của cấu hình khỏi seed train. Điểm cao nhất được chọn nên thiên cao. Kết luận nằm ở chấm cuối trên seed train 201–203.
- 10 lượt tốn 20,2 giờ Kaggle CPU, 76–92 bước/giây.
- Nhánh random chọn random-0 theo quy tắc đã khóa (trung bình hậu nghiệm lớn nhất trong các điểm đã thử). Baseline và random được chấm cuối
  trong lúc Bayesian Optimization còn tìm, vì cấu hình hai nhánh này không phụ thuộc lượt bayes. Số bước, seed và bộ chấm không đổi.

### Chấm cuối baseline và random, seed train 201–203

Ba notebook đợt 3a, 19,7 giờ Kaggle CPU, 86–91 bước/giây. Mỗi lượt train 1.003.520 bước từ trọng số 1-4, chỉ chấm checkpoint cuối, 20 lượt trên
mỗi seed 9001, 9002, 9003. Cấu hình khóa ở `bayes/chosen.json` trước khi train: baseline lr 2,5 × 10⁻⁴, β 0,01; random lấy random-0, lr 3,9 × 10⁻⁴,
β 0,0042. Ba notebook ghi cùng một `chosen.json`, và 10 lượt tìm kiếm trong output trùng từng tệp với bản trong repo.

| Seed train | Nhánh | Cờ 9001 | Cờ 9002 | Cờ 9003 | Tổng | Cờ ở 100 lượt train cuối | Lượt chấm dừng ở x ≥ 3.500 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 201 | baseline | 17/20 | 18/20 | 18/20 | 53/60 | 87% | 0/60 |
| 201 | random | 0/20 | 0/20 | 1/20 | 1/60 | 7% | 52/60 |
| 202 | baseline | 0/20 | 0/20 | 0/20 | 0/60 | 0% | 56/60 |
| 202 | random | 0/20 | 0/20 | 0/20 | 0/60 | 0% | 55/60 |
| 203 | baseline | 19/20 | 19/20 | 18/20 | 56/60 | 81% | 0/60 |
| 203 | random | 19/20 | 19/20 | 20/20 | 58/60 | 95% | 0/60 |
| | **baseline** | | | | **109/180** | | |
| | **random** | | | | **59/180** | | |

Random trừ baseline, cùng seed train: −52 (201), +0 (202), +2 (203).

- **Không kết luận random search hơn hay kém baseline.** Với 3 cặp, p hai phía nhỏ nhất của phép đảo dấu là 0,25. Hai cặp gần hòa, một cặp lệch
  52 cờ. Tổng 109 với 59 chủ yếu do một seed.
- Kết quả có hai kiểu, không có mức giữa. Ba lượt lấy cờ 53–58/60 và không lượt chấm nào tới vùng warp. Ba lượt còn lại được 0–1/60, 52–56/60 lượt
  chấm dừng ở x ≥ 3.500, tức kẹt ở bẫy warp đã thấy ở mục 3.
- Seed train ảnh hưởng mạnh hơn cấu hình. Ở seed 202 cả hai cấu hình kẹt warp, ở seed 203 cả hai lấy cờ. Chỉ seed 201 tách hai nhánh.
- random-0 được 27/40 ở validation nhưng chỉ 59/180 (33%) trên seed mới, thấp hơn baseline 109/180 (61%). Đúng như cảnh báo ở trên: điểm được
  chọn vì cao nhất trên một seed train thì thiên cao.
- Tỷ lệ cờ ở 100 lượt train cuối khớp kết quả chấm ở cả 6 lượt (81–95% với lượt tốt, 0–7% với lượt kẹt). Ở ba lượt tốt, cờ đầu tiên khi train
  xuất hiện ở bước 272–321 nghìn.
- Nhánh random đã tốn thêm 6.021.120 bước train để chọn cấu hình mà không hơn baseline ở chấm cuối.

### Thưởng cờ 5 và 30 (tùy chọn)

Giữ cấu hình và seed train 1000 của init-0, chỉ đổi thưởng cờ khi train. Chấm bằng bộ chấm gốc, không shaping. Notebook `optional_flag_bonus`,
4,3 giờ Kaggle CPU.

| Lượt | Thưởng cờ | Cờ khi train | Cờ 8101 | Cờ 8102 | Tổng | x cuối TB khi chấm | 100 lượt train cuối dừng ở x ≥ 3.500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| init-0 | 10 | 1/3.218 | 1/20 | 0/20 | 1/40 | 2.995 / 3.123 | 70 |
| flag-5 | 5 | 1/3.210 | 0/20 | 0/20 | 0/40 | 3.420 / 3.265 | 71 |
| flag-30 | 30 | 1/3.211 | 0/20 | 0/20 | 0/40 | 3.009 / 3.335 | 74 |

- **Phép thử này không đo được tác dụng của thưởng cờ.** Thưởng cờ chỉ được trả khi lấy cờ. Cả ba lượt lấy cờ đúng một lần khi train, ở cùng
  bước 468.784. Trước đó ba lượt trùng nhau ở cả 2.893 lượt chơi đầu (cùng bước, cùng x, cùng thưởng), vì cùng seed và chưa lượt nào nhận thưởng
  cờ. Thưởng cờ chỉ có thể tác động trong 133 nghìn bước cuối, từ đúng một lần nhận thưởng.
- Chênh lệch 1/40 với 0/40 là nhiễu từ đoạn train cuối, không phải tác dụng của mức thưởng.
- Cả ba đều kẹt ở bẫy warp: khoảng 70% lượt train cuối dừng ở x ≥ 3.500, xa hơn điểm lấy cờ x 3.161. Vấn đề ở 4-2 là mô hình hiếm khi tới cờ,
  nên chỉnh độ lớn thưởng cờ không giúp được. Muốn đo thưởng cờ thì phải dùng cấu hình đã lấy cờ thường xuyên khi train, như random-0, và nhiều seed.

## 6. Dự đoán trạng thái quan trọng trên 100 lượt mới

Hiền chạy các notebook phân nhánh của Cúc (commit `fb5e7dd`). Cúc kiểm lại độc lập: cả ba tập khớp bảng 100 lượt, `metrics.csv` tính lại trùng
bản của Hiền ở mọi ô, ảnh test trùng mã băm 55/55 với bản Linh dùng để dự đoán.

| Tập | Lượt gốc | Trạng thái | Nhánh | Seed mỗi trạng thái | D ≥ 0,5 | Mốc không tới |
|---|---:|---:|---:|---:|---:|---:|
| Train | 59 | 116 | 4.060 | 5 | 14 | 4 |
| Validation | 11 | 22 | 1.540 | 10 | 6 | 2 |
| Test | 28 | 55 | 3.850 | 10 | 6 | 1 |

Linh chọn MLP vì có PR-AUC validation cao nhất (0,574; entropy thấp 0,417), rồi khóa mô hình lúc 09:53 ngày 22/12. Tệp nhãn test được tạo lúc
15:00. Trước khi mở, Cúc kiểm mã băm mô hình và dự đoán khớp `manifest.json`, dự đoán đủ 55 trạng thái. Test được mở và chấm một lần.

| Nhóm test | Trạng thái (lượt) | D ≥ 0,5 | Chỉ số | Hằng | Entropy cao | Entropy thấp | **MLP** |
|---|---:|---:|---|---:|---:|---:|---:|
| Tất cả | 55 (28) | 6 | PR-AUC | 0,11 | 0,08 | 0,38 (0,08–0,74) | **0,29** (0,11–0,70) |
| | | | Tỷ lệ quan trọng trong 20% điểm cao nhất | 0,11 | 0 | 0,18 (2/11) | **0,27** (3/11) |
| | | | Spearman với D | – | −0,05 | 0,05 | **0,29** (−0,01–0,56) |
| B11, C11, C33 đã gặp | 41 (21) | 3 | PR-AUC | 0,07 | 0,08 | 0,41 (0,04–1,00) | **0,34** (0,12–0,92) |
| B33 chưa gặp | 14 (7) | 3 | PR-AUC | 0,21 | 0,17 | 0,70 (0,33–1,00) | **0,37** (0,07–1,00) |

Ngoặc là khoảng bootstrap 95% lấy mẫu lại theo lượt gốc.

- MLP xếp trạng thái quan trọng lên trên tốt hơn đoán hằng, nhưng cận dưới PR-AUC (0,11) chạm đúng mức đoán hằng.
- MLP **không hơn rõ** quy tắc entropy thấp: kém hơn ở PR-AUC, nhỉnh hơn ở tỷ lệ trong 20% đầu và tương quan với D. Mọi khoảng chồng nhau.
- PR-AUC của MLP giảm từ 0,57 ở validation xuống 0,29 ở test. Validation đã dùng để chọn mô hình nên điểm đó thiên cao.
- B33 chỉ có 7 lượt, dưới ngưỡng 10 lượt độc lập của giao thức, nên **không kết luận** về chuyển giao sang checkpoint chưa gặp.
- Kết luận: với 6 trạng thái quan trọng trong test, **chưa có bằng chứng predictor hữu ích hơn entropy**. Muốn kết luận cần thêm lượt test.

Nhãn test và bảng chấm đầy đủ giữ ngoài Git, ở `test-PRIVATE/` (máy của Cúc). Công cụ ghi dấu đã mở test và từ chối chấm lại.

## 7. Trả lời trước hai câu phản biện

**"Có chọn ca đẹp không?"**

- Ba ca minh họa B11-01, Chi-02, Chi-21 do người chọn sau khi xem phát lại. Vì vậy chúng chỉ để minh họa, không nằm trong train, validation hay test.
- 100 lượt và mốc x được rút bằng seed cố định trong `predictor-splits-v1.csv`. Bảng này được khóa bằng SHA-256 trong `protocol_supplement.json`
  trước khi chạy nhánh nào. Mốc không tới được thì ghi vào `excluded.csv`, không rút mốc thay thế.
- Test chỉ mở một lần, sau khi mô hình được khóa. Cúc giữ nhãn, Linh chỉ thấy ảnh và đặc trưng.
- Kết quả bất lợi được giữ nguyên trong báo cáo: Chi-21 có D = 0,30, dưới ngưỡng; MLP không hơn entropy thấp; 4/5 điểm khởi đầu được 0–1/40 cờ.
- Seed validation 8101, 8102 dùng để chọn cấu hình. Seed chấm cuối 9001–9003 và seed train 201–203 chưa dùng ở bước chọn.

**"Cải thiện có phải vì dùng thêm bước mô phỏng không?"**

| Khoản | Baseline | Random search | Bayesian Optimization |
|---|---:|---:|---:|
| Train khi tìm cấu hình | 0 | 10 × 602.112 = 6.021.120 | 10 × 602.112 = 6.021.120 |
| Bước chấm validation khi tìm | 0 | 328.616 | chờ đợt 2 |
| Train chấm cuối, mỗi seed train | 1.003.520 | 1.003.520 | 1.003.520 |
| Chấm cuối | 60 lượt × 3 seed train | như baseline | như baseline |

- Ở vòng chấm cuối, ba nhánh có cùng số bước train, cùng seed train và cùng bộ chấm. So sánh này không lợi về bước mô phỏng.
- Hai nhánh tìm kiếm tốn thêm khoảng 6 triệu bước để chọn cấu hình. Nếu chúng thắng baseline, phải báo kèm chi phí này. Hai nhánh tìm kiếm
  dùng chung 5 điểm khởi đầu và có cùng ngân sách, nên so random với Bayesian Optimization là công bằng.
- Với predictor, nhãn test tốn 3.850 nhánh, tức 3,58 triệu bước mô phỏng cho 55 trạng thái. Predictor chỉ đáng dùng nếu thay được phần chi phí
  này, mà kết quả ở mục 6 chưa cho thấy điều đó.

## 8. Chưa có kết quả

| Việc | Đang chờ |
|---|---|
| 5 lượt Bayesian Optimization | Notebook đợt 2 |
| Chấm cuối Bayesian Optimization | Notebook đợt 3b, sau đợt 2 |
| Chấm độc lập 15 checkpoint vòng 3 của Chi | Output Kaggle của Chi. Cách chấm đã khóa ở mục 8 của `PROTOCOL_SUPPLEMENT.md` |

## 9. Pilot của Hiền

Đủ 840/840 nhánh, 24 trạng thái, 5 seed. Không có nhánh hỏng hay trùng.

| Nhóm | Trạng thái | D ≥ 0,5 | D_cv ≥ 0,5 |
|---|---:|---:|---:|
| B11, C11, C33 | 18 | 2 | 1 |
| B22 | 6 | 2 | 2 |

Pilot chỉ dùng để thử mã, không vào train, validation hay test. Cách chia 100 lượt mới và nhãn D ≥ 0,5 theo mục 6.1 của kế hoạch, xem `PROTOCOL_SUPPLEMENT.md`.
