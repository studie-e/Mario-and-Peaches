# Kiểm chứng phân nhánh bảy hành động trên 4-2 · Báo cáo của Cúc

Giao thức khóa trong `protocol.json` trước khi mở nhánh nào. Người chạy: Hiền (105 nhánh, ba ca) và Cúc (84 nhánh, ca Chi-21).

## 1. Dữ liệu đã nhận và đã kiểm

| Bộ | Trạng thái | Seed tiếp diễn | Nhánh | Bộ đủ bảy hành động | Hàng bị loại | Bước môi trường của nhánh |
|---|---:|---:|---:|---:|---:|---:|
| `branches.csv` (Hiền) | 3 | 4101–4105 | 105 | 15/15 | 0 | 94.384, cộng 23.660 bước phát lại |
| `chi21_12_seeds.csv` (Cúc) | 1 | 12 trong 30 seed đã khóa | 84 | 12/12 | 0 | 92.721, cộng 2.892 bước phát lại |

- Ba lượt đối chứng khớp bản ghi gốc về số bước, x cuối, cờ và hành động mạng đề xuất.
- Hai người viết mã riêng. Trên 35 nhánh chung của Chi-21, cờ, x cuối và số bước trùng 35/35.
- q, D, R của Hiền tính lại từ dữ liệu thô, lệch dưới 2 × 10⁻⁷.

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

## 4. Chi-21, kết quả tạm với 12 seed

Ba hành động có A: mỗi hành động 4/12. Bốn hành động còn lại: 0/12. So hành động gốc (phải+A+B) với phải+B, có 4 cặp chỉ hành động gốc thắng và 0 cặp
ngược lại, McNemar p = 0,125. Lượt chạy dừng giữa chừng nên chưa dùng để kết luận. Bản đủ 30 seed chạy bằng `wave1_branches_chi21.ipynb`.

Đáng chú ý, tại bước này mạng dành 92,5% cho **thả nút**, hành động thua 12/12. Lượt gốc thắng nhờ rút trúng hành động có xác suất 6,3%.

## 5. Chưa có kết quả

| Việc | Đang chờ |
|---|---|
| Chi-21 đủ 30 seed, R tách nhóm seed | Notebook đợt 1 |
| Đánh giá trên lượt mới | Notebook train và validation theo bảng 100 lượt |
| Bayesian Optimization và random search | Notebook đợt 1, 2 |
| Chấm cuối trên seed train 201–203 | Notebook đợt 3 |
| Chấm mô hình dự đoán, β(s) | Đầu ra của Linh và Chi |

## 6. Pilot của Hiền

Đủ 840/840 nhánh, 24 trạng thái, 5 seed. Không có nhánh hỏng hay trùng.

| Nhóm | Trạng thái | D ≥ 0,5 | D_cv ≥ 0,5 |
|---|---:|---:|---:|
| B11, C11, C33 | 18 | 2 | 1 |
| B22 | 6 | 2 | 2 |

Pilot chỉ dùng để thử mã, không vào train, validation hay test. Cách chia 100 lượt mới và nhãn D ≥ 0,5 theo mục 6.1 của kế hoạch, xem `PROTOCOL_SUPPLEMENT.md`.
