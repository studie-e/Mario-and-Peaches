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

## 6. Chưa có kết quả

| Việc | Đang chờ |
|---|---|
| Đánh giá trên lượt mới | Notebook train và validation theo bảng 100 lượt |
| 5 lượt Bayesian Optimization | Notebook đợt 2 |
| Chấm cuối trên seed train 201–203 | Notebook đợt 3 |
| Chấm mô hình dự đoán, β(s) | Đầu ra của Linh và Chi |

## 7. Pilot của Hiền

Đủ 840/840 nhánh, 24 trạng thái, 5 seed. Không có nhánh hỏng hay trùng.

| Nhóm | Trạng thái | D ≥ 0,5 | D_cv ≥ 0,5 |
|---|---:|---:|---:|
| B11, C11, C33 | 18 | 2 | 1 |
| B22 | 6 | 2 | 2 |

Pilot chỉ dùng để thử mã, không vào train, validation hay test. Cách chia 100 lượt mới và nhãn D ≥ 0,5 theo mục 6.1 của kế hoạch, xem `PROTOCOL_SUPPLEMENT.md`.
