# PPO cho Mario · Một quyết định có thể đảo kết quả cả màn?

**Nhóm 10 · Tổng hợp thực nghiệm và kế hoạch nghiên cứu tiếp theo · 22/12/2026**

> Ở bước 189 của màn 4-2, Mario định chạy sang phải và nhảy. Nhóm thay hành động đó bằng cách thả hết nút trong bốn khung hình. Ngay sau đó, hai lượt chơi có cùng vị trí ngang và chỉ lệch một pixel theo chiều cao. Mười quyết định sau, độ lệch tăng lên 154 pixel. Một lượt hết giờ, lượt kia lấy cờ.

**Đề xuất cho buổi họp** — Chốt cách chấm trước khi tăng ngân sách train. Trong [thử nghiệm PPO trên màn 4-2](../results/ppo-adaptive/hien-v2/wave2/README.md), thứ hạng giữa β cố định và β(s) đảo ở cả ba seed train khi thay cách lấy mẫu hành động lúc đánh giá.

### Đọc nhanh trong một phút

- **Một quyết định có thể đảo kết quả.** Trong ba trường hợp nhóm chọn để phân tích, hai lượt thua chuyển thành thắng và một lượt thắng chuyển thành thua. Chưa biết hiệu quả trung bình của cách can thiệp này.
- **Đi xa có thể dẫn tới sai đường.** Cả 2.502 lượt train đi vào dải warp đều bị cắt vì kẹt. C11 thắng 58/60, nhưng cùng công thức thưởng ở C33 lại thắng 0/60.
- **Hai hệ số γ tương tác với nhau.** Trên 1-1 ở ngân sách 1M, cặp 0,90/0,90 dẫn đầu với 107/120. Khi tăng γ chuẩn hóa, kết quả tốt lên hay xấu đi còn phụ thuộc γ GAE.
- **Cùng điểm vẫn có thể dựa vào tín hiệu khác nhau.** Hai mạng 1-4 cùng thắng 100/100 nhưng phản ứng ngược chiều khi nhóm xóa lịch sử chuyển động ở đoạn chạy thẳng.

| Phần | Câu hỏi cần trả lời |
|---|---|
| 1 | Can thiệp đúng một lần đã thay đổi ba lượt chơi ra sao? |
| 2–3 | Vì sao đường thua vẫn nhận thưởng cao? Chặn thưởng có giải quyết được không? |
| 4–6 | Hai hệ số γ, lịch sử ảnh và cách đánh giá ảnh hưởng thế nào? |
| 7 | Các thử nghiệm trước đây dẫn tới ba checkpoint nộp bài ra sao? |
| 8–9 | Nhóm nên thử gì tiếp, đo bằng cách nào và ai phụ trách? |
| 10 | Tăng khám phá ở các trạng thái quan trọng có giúp Mario lấy cờ nhiều hơn? |
| Phụ lục | Đọc số liệu chi tiết và tái hiện kết quả ở đâu? |

**Quy ước** — Một lượt chơi kết thúc thành công khi môi trường trả về `flag_get = true`. Số cờ chia số lượt là tỷ lệ thắng. Một lượt huấn luyện gồm nhiều lượt chơi. Seed huấn luyện quyết định một lần học của mạng. Seed đánh giá dùng để chấm mạng đã cố định. Điểm chấm gốc, phép đo trong lúc học và các lượt can thiệp được báo cáo riêng.

## 1. Thay một quyết định, giữ nguyên mạng

### Ba tình huống đã phát lại tới cuối

Mỗi cặp bắt đầu từ cùng checkpoint, cùng trạng thái đầu và cùng chuỗi lấy mẫu ngẫu nhiên. Ở bước được chọn, nhóm vẫn cho mạng lấy mẫu rồi thay hành động thực thi đúng một lần. Sau tối đa bốn khung hình, mạng tự điều khiển tiếp. Vì các ảnh tiếp theo có thể khác nhau, mạng có thể tự chọn những hành động khác nhau về sau.

| Checkpoint và lượt gốc | Bước | Hành động gốc → thay thế | Xác suất mạng gán cho hành động thay thế | Kết quả gốc | Kết quả sau can thiệp |
|---|---:|---|---:|---|---|
| B11, lượt 1 | 189 | Phải + A + B → thả hết nút | 0,003429% | Thua, 1.979 bước, x = 3.538 | **Thắng, 408 bước**, x = 3.161 |
| Chi 1M, lượt 2 | 248 | A → trái | 0,0001517% | Thua, 2.000 bước, x = 3.567 | **Thắng, 401 bước**, x = 3.161 |
| Chi 1M, lượt 21 | 242 | Phải + A + B → phải + B | 0,3187% | **Thắng, 422 bước**, x = 3.161 | Thua, 2.000 bước, x = 3.569 |

B11 là nhánh B, seed train 11. Chi 1M là checkpoint 4-2 cũ của Chi. Cả ba lượt lấy từ seed chấm 2026. B11 chờ 26 bước đầu, hai lượt của Chi cùng chờ 5 bước. A là nút nhảy, B là nút chạy nhanh. Xác suất trong bảng là xác suất **chọn nút tại đúng trạng thái đó**, hoàn toàn khác xác suất thắng khi chọn nút.

**Điều đáng xem khi demo**

- **B11.** Nhóm đã đối chiếu đủ 188 bước đầu và mã băm của bốn ảnh đầu vào tại bước 189. Mạng lấy mẫu cùng hành động ở cả hai nhánh. Sau khi đổi nút, cả hai cùng x = 1.966, y lần lượt bằng 197 và 196. Tại bước 199, y bằng 285 và 131. Thử thay bằng “phải” hoặc “phải + B” ở cùng bước đều thua tại x = 3.010. Chỉ nói “bỏ nhảy là thắng” sẽ bỏ sót hai phản ví dụ này.
- **Chi, lượt 2.** Dù bấm trái, x vẫn tăng từ 2.472 lên 2.484 do Mario còn đà. Đến bước 253, x chỉ lệch một pixel nhưng y lệch 15 pixel. Nhánh can thiệp rơi xuống đường dưới và mạng tự đi tiếp tới cờ.
- **Chi, lượt 21.** Bỏ A ở bước 242 khiến mạng đi tới warp. Trong cùng lượt, một số thay đổi khác quanh bước 250 vẫn cho kết quả thắng. Thời điểm can thiệp quan trọng.

**Kết luận đã kiểm chứng.** B11 chỉ thắng **1/60** khi chấm gốc, song trong trường hợp trên, sau một thay đổi ngắn, mạng vẫn hoàn thành được phần còn lại. Hai lượt của Chi cho thấy có thể đảo kết quả theo cả hai chiều. Các quyết định đáng chú ý đã xuất hiện trước mốc x = 2.700 mà nhóm từng dùng để phân tích.

**Giới hạn.** Nhóm chọn ba tình huống sau khi thử nhiều thời điểm và hành động. Không dùng tỷ lệ “2/3” để ước lượng hiệu quả. Chưa biết thay nút ấy có tăng xác suất thắng trung bình, có tối ưu trong bảy hành động hay có áp dụng được cho trạng thái khác. Một pixel là sai khác quan sát được về độ cao. Can thiệp cũng có thể thay đổi vận tốc và trạng thái khác của giả lập. Điểm chấm gốc giữ nguyên.

## 2. Màn 4-2 · Vì sao đi xa hơn lại thua?

### 2.1. Một thất bại có thể chiếm rất nhiều thời gian

Trước khi học riêng 4-2, dùng trực tiếp hai checkpoint 1-1 và 1-4 đều đạt 0/20, x cuối trung bình lần lượt khoảng 236 và 216. Sau khi học 4-2, bản Chi tại 1.003.520 bước đạt 6/100. Nhóm phát lại đủ 100 lượt, đối chiếu số bước chờ, độ dài, x cuối từng lượt và tổng số cờ với dữ liệu gốc.

| Đại lượng | Kết quả | Cách đọc |
|---|---:|---|
| Lượt kết thúc trong dải warp, x từ 3.518 đến 3.569 | 56/100 | Đếm lượt |
| Số bước của 56 lượt đó | 111.427/127.592 = 87,3% | Bao gồm cả hành trình tới warp |
| Số bước thực sự ở trong dải | 91.523/127.592 = 71,7% | Đếm x sau từng hành động, bỏ bước chờ đầu lượt |

Một lượt kết thúc trong dải kéo dài trung bình khoảng 1.990 bước, so với khoảng 417 bước của lượt lấy cờ. Khi tính chi phí đánh giá, cần báo cáo cả số lượt lẫn số bước. Khi train có luật cắt kẹt, tỷ trọng phải đo lại.

### 2.2. Tách ba cách thưởng trên cùng hai chuỗi hành động

Mọi nhánh giữ thưởng x cơ sở, khoảng 1/30 điểm mỗi pixel tiến thông thường, cùng các thành phần thời gian, chết, xu và kẻ địch. Cả ba cộng 10 khi lấy cờ, phạt 0,05 mỗi bước sau 30 bước không lập kỷ lục và cắt sau 150 bước không tiến. Chỉ khoản thưởng thêm cho kỷ lục x thay đổi.

| Nhánh | Luật thưởng tiến độ |
|---|---|
| A | Không cộng thêm khi lập kỷ lục x |
| B | Cộng 0,01 cho mỗi pixel kỷ lục hợp lệ |
| C | Như B, chỉ cộng tới x = 3.161. Vẫn dùng kỷ lục thực khi xét kẹt |

Nhóm lấy lượt 2 và 21 của Chi, áp lại từng luật trên cùng hành động. Lượt warp bị cắt ở bước 510 theo luật train, còn lượt chấm gốc kéo dài 2.000 bước. Lượt cờ kết thúc ở bước 422. Mốc so sánh là lần đầu x ≥ 2.700, tương ứng bước 267 và 279. Đây là mốc đo chung, hai trạng thái khi đến đó đã khác nhau.

| Đường, luật | Cơ sở | Thêm theo x | Cờ | Kẹt | Tổng cả lượt | Tổng từ mốc | G từ mốc, γ = 0,99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warp A | 114,33 | 0 | 0 | −6,00 | 108,33 | 21,47 | **18,14** |
| Cờ A | 105,77 | 0 | 10 | −3,05 | 112,72 | **25,25** | 12,33 |
| Warp B | 114,33 | 35,27 | 0 | −6,00 | 143,60 | 30,20 | **24,07** |
| Cờ B | 105,77 | 31,21 | 10 | −3,05 | 143,93 | 29,87 | 15,44 |
| Warp C | 114,33 | 31,21 | 0 | −6,00 | 139,54 | 26,14 | **21,97** |
| Cờ C | 105,77 | 31,21 | 10 | −3,05 | 143,93 | **29,87** | 15,44 |

**Chiết khấu có thể đảo thứ tự.** Với A, đường cờ dẫn 3,78 điểm khi cộng thẳng từ mốc, rồi thua 5,81 điểm khi tính G = Σ γᵏrₖ. Khoản +10 đến sau 143 bước chỉ còn đóng góp khoảng 10 × 0,99¹⁴³ = **2,38** tại mốc. Khi tính lại trên hai chuỗi này ở vùng γ gần 1, thứ tự đảo lại quanh 0,99810 với A và 0,99827 với C. Với B, ngay tại γ = 1, đường warp vẫn hơn khoảng 0,33 điểm tính từ mốc.

**Giới hạn thưởng giải quyết được phần nào?** Trên lượt warp, C bỏ 406 × 0,01 = 4,06 điểm và giữ nguyên lượt cờ. G của warp vẫn cao hơn. Đây là tổng chiết khấu trước chuẩn hóa trên hai đường đã ghi. PPO khi học còn dùng chuẩn hóa, dự báo critic và giá trị ước lượng ở chỗ cắt. Không suy ra γ tối ưu hay quyết định của mạng chỉ từ bảng này.

## 3. Huấn luyện lại 4-2 · Phần thưởng có làm đổi hành vi?

### Giao thức của đợt 17 mô hình

- **9 mô hình 4-2** cùng lấy trọng số 1-4 của Chi, đặt bước về 0, dùng Adam mới. Cố định γ GAE và γ chuẩn hóa ở 0,99. Chạy A/B/C với từng seed 11, 22, 33. **8 mô hình 1-1** ở mục 4 học từ đầu.
- Mỗi lần học dùng 16 môi trường × 256 bước = 4.096 mẫu mỗi đợt, 8 minibatch, 4 epoch, λ GAE = 0,95, clip = 0,2. Tốc độ học ban đầu 0,00025, giảm tuyến tính. CPU, 2 luồng Torch, 14 lần trên Kaggle và 3 lần trên WSL.
- Lịch 1 triệu bước làm tròn lên 245 đợt, tức 1.003.520 bước mỗi mô hình. Lưu ở 503.808 và 1.003.520 bước. Tổng cộng **17.059.840 bước và 34 checkpoint**. Chọn mốc cuối theo giao thức đã định.
- Mỗi mô hình chấm 20 lượt cho từng seed 2026, 123 và 731, tổng **51 tệp kết quả, 1.020 lượt**. Cùng bộ chấm gốc trên WSL, tắt shaping và chuẩn hóa thưởng, tối đa 3.000 bước. Các lần chấm nhanh 5 lượt chỉ để theo dõi. Ngưỡng 16/20 áp dụng riêng cho từng bộ 20.

### 3.1. C dẫn đầu về tổng số cờ, kết quả thay đổi mạnh theo seed

| Nhánh | Seed train 11 | Seed train 22 | Seed train 33 | Gộp ba seed |
|---|---:|---:|---:|---:|
| A | 42/60 | 0/60 | **48/60** | 90/180 · 50,0% |
| B | 1/60 | **56/60** | 40/60 | 97/180 · 53,9% |
| C | **58/60** | 54/60 | 0/60 | **112/180 · 62,2%** |
| B trừ A, số cờ | −41 | +56 | −8 | +7 |
| C trừ B, số cờ | +57 | −2 | −40 | +15 |

**Mỗi seed có một nhánh thắng khác nhau.** C11 là checkpoint tốt nhất trong chín bản đã chấm. C33 lại trượt cả 60 lượt. Chưa đủ bằng chứng rằng chặn thưởng sau đích giúp ổn định hơn. Mỗi nhánh chỉ có ba lần học, dù đã chơi 180 lượt đánh giá.

| Bản | Cờ theo seed chấm 2026 / 123 / 731, mỗi seed 20 lượt | Bước thắng đầu khi train | Lượt train vào warp | % bước train ở warp | % lượt bị cắt vì kẹt | % tới x ≥ 2.700 | Lượt chấm kết thúc ở warp / 60 |
|---|---|---:|---:|---:|---:|---:|---:|
| A11 | 14 / 13 / 15 | 305.264 | 9 | 0,14 | 1,73 | 27,44 | 0 |
| B11 | 1 / 0 / 0 | 219.376 | 839 | 12,94 | 22,33 | 29,70 | 55 |
| C11 | 19 / 20 / 19 | 234.528 | 1 | 0,02 | 2,44 | 38,31 | 0 |
| A22 | 0 / 0 / 0 | 408.528 | 426 | 6,60 | 10,85 | 22,18 | 38 |
| B22 | 18 / 19 / 19 | 274.208 | 1 | 0,02 | 2,86 | 39,62 | 0 |
| C22 | 19 / 18 / 17 | 289.216 | 1 | 0,02 | 4,65 | 38,75 | 0 |
| A33 | 18 / 15 / 15 | 308.192 | 2 | 0,03 | 5,22 | 38,97 | 0 |
| B33 | 12 / 13 / 15 | 230.880 | 1 | 0,02 | 2,49 | 34,43 | 0 |
| C33 | 0 / 0 / 0 | 314.624 | 1.222 | 18,90 | 31,59 | 33,42 | 59 |

**Ba kết quả đáng chú ý từ log**

1. Trong **38.237 lượt train đã kết thúc**, 2.502 lượt có ít nhất một bước trong dải warp. Cả 2.502 đều kết thúc do luật cắt kẹt, không lượt nào lấy cờ. Điều này đúng trong cấu hình có cắt sớm của nhóm. Chưa thể suy ra mọi đường vào warp đều vô phương thoát trong trò chơi gốc.
2. Ba bản ít cờ nhất A22, B11, C33 đều từng lấy cờ khi học. Khi chấm, chúng chỉ thắng **1/180**, có 152/180 lượt kết thúc trong dải warp. Sáu bản còn lại thắng **298/360**, không lượt nào kết thúc trong dải đó. Đây là cách nhóm dữ liệu sau khi quan sát kết quả.
3. C33 có lợi tức thô trung bình **135,02** trong 100 lượt train cuối và x cuối trung bình **3.499,6** trong 60 lượt chấm, nhưng thắng **0/60**. Chỉ nhìn lợi tức hoặc x có thể khiến nhóm chọn nhầm checkpoint. Cần xem cờ, đường đi và lý do kết thúc cùng nhau.

### 3.2. B và C bắt đầu khác nhau khi nào?

Đối chiếu log từng đợt cập nhật B và C cùng seed, bỏ cột tốc độ máy. Cột “thưởng bị chặn” cộng phần bonus mà C đã bỏ trên chính các bước C trải qua. Sau khi hai mạng đi khác đường, đại lượng này không còn là hiệu tổng thưởng B trừ C.

| Seed | Số đợt đầu có log khớp | Bước cuối đợt đầu có khác biệt | Số đợt C chặn thưởng / 245 | Tổng thưởng bị chặn | B → C, cờ / 60 |
|---|---:|---:|---:|---:|---:|
| 11 | 38 | 159.744 | 1 | 3,77 | 1 → 58 |
| 22 | 60 | 249.856 | 1 | 3,77 | 56 → 54 |
| 33 | 32 | 135.168 | 182 | 4.758,22 | 40 → 0 |

Ở seed 11, 1.607 dòng đầu trong log lượt chơi trùng nhau. Đợt thứ 39 ghi tổng thưởng thô 1.419,10 ở B và 1.415,33 ở C. Cùng đợt đó, loss của actor và critic bắt đầu khác nhau trong log. Chỉ **1 trong 4.391 lượt hoàn tất của C11** bị giảm thưởng. Sau đó B11 có 839 lượt vào warp, C11 có một lượt.

**Diễn giải.** Thay đổi nhỏ về thưởng có thể làm thay đổi ước lượng lợi thế, gradient, xác suất hành động và dữ liệu thu tiếp theo. Seed 22 cũng bị giảm 3,77 điểm nhưng C lại ít hơn B hai cờ. Các log khớp chưa xác nhận mọi tensor, trạng thái giả lập và phép tính số học giống hệt nhau. Để kiểm tra quan hệ nhân quả, cần lưu trạng thái ngay trước đợt 39 và chỉ thay mức thưởng trong lần cập nhật đó.

## 4. Màn 1-1 · Vì sao thay cùng một γ lại cho kết quả trái chiều?

Trong mã cũ, `algo.gamma` vừa chi phối cách GAE tính lợi thế từ phần thưởng tương lai, vừa được dùng để chuẩn hóa thưởng. Nhóm tách `env.gamma` để kiểm tra từng cơ chế. Nếu bỏ qua tùy chọn mới, mã vẫn dùng `algo.gamma` như trước.

| γ GAE | γ chuẩn hóa | Seed 11 | Seed 22 | Tổng | AUC train, seed 11 / 22 |
|---:|---:|---:|---:|---:|---:|
| 0,90 | 0,90 | 52/60 | 55/60 | **107/120 · 89,2%** | 0,2965 / 0,3833 |
| 0,90 | 0,99 | 30/60 | 31/60 | 61/120 · 50,8% | 0,2345 / 0,1899 |
| 0,99 | 0,90 | 4/60 | 6/60 | 10/120 · 8,3% | 0,0298 / 0,0135 |
| 0,99 | 0,99 | 29/60 | 16/60 | 45/120 · 37,5% | 0,1628 / 0,0918 |

AUC là diện tích dưới đường tỷ lệ thắng trong train chia cho số bước. Mỗi mốc dùng tối đa 100 lượt vừa hoàn tất. Chỉ cặp 0,90/0,90 chạm 80% trong cửa sổ này, lần đầu tại 946.176 và 888.832 bước.

| Thay một hệ số từ 0,90 lên 0,99 | Δ cờ seed 11 | Δ cờ seed 22 | Δ AUC seed 11 / 22 |
|---|---:|---:|---:|
| γ chuẩn hóa, giữ γ GAE = 0,90 | −22 | −24 | −0,0620 / −0,1934 |
| γ chuẩn hóa, giữ γ GAE = 0,99 | +25 | +10 | +0,1330 / +0,0782 |
| γ GAE, giữ γ chuẩn hóa = 0,90 | −48 | −49 | −0,2667 / −0,3698 |
| γ GAE, giữ γ chuẩn hóa = 0,99 | −1 | −15 | −0,0718 / −0,0982 |

**Kết luận.** Tác động của γ chuẩn hóa đổi chiều theo γ GAE trên cả hai seed. Độ lệch chuẩn thưởng thô trung bình mỗi đợt nằm trong khoảng 0,1695–0,2134. Sau chuẩn hóa, khoảng này là 0,1229–0,1606 với γ chuẩn hóa 0,90 và 0,0261–0,0300 với 0,99. Thang thưởng thay đổi rõ, nhưng chưa chứng minh đó là cơ chế duy nhất. Ưu tiên **0,90/0,90 cho 1-1 trong ngân sách 1M**. Không ngoại suy sang 4-2 hoặc thay bản nộp 3M từ kết quả này.

## 5. Mạng dùng thông tin chuyển động thế nào?

Hai mạng 1-4 của Chi và Linh cùng đạt 100/100. Nhóm giữ nguyên trọng số, chọn 9 thời điểm trước cú nhảy và 13 thời điểm chạy thẳng trong một lượt của Chi. Đưa vào cả hai mạng bốn ảnh đúng thứ tự, bốn bản sao ảnh cuối hoặc ba ảnh đầu đảo thứ tự, giữ nguyên ảnh cuối. P(A) cộng xác suất mọi tổ hợp có nút nhảy.

| Mạng và tình huống | P(A) đúng thứ tự | P(A) lặp ảnh cuối | P(A) đảo ba ảnh đầu | Độ lệch tuyệt đối trung bình của critic khi lặp / đảo |
|---|---:|---:|---:|---:|
| Chi, trước nhảy | 99,83% | 77,43% | 92,98% | 0,493 / 0,273 |
| Linh, trước nhảy | 44,41% | 37,18% | 34,28% | 0,627 / 0,258 |
| Chi, chạy thẳng | 1,28% | 55,65% | 10,32% | 0,301 / 0,143 |
| Linh, chạy thẳng | 22,68% | 15,30% | 15,44% | 0,445 / 0,259 |

**Kết luận.** Hai mạng phản ứng theo hai hướng khác nhau khi mất lịch sử ảnh ở đoạn chạy thẳng. Mẫu lấy từ Chi có thể thiên về hành vi của Chi. Các ảnh biến đổi có thể nằm ngoài phân phối huấn luyện. Phép đo này chưa cho biết tỷ lệ thắng khi mất lịch sử hoặc mạng nào khái quát tốt hơn.

Trên 4-2, nhóm còn đo bảy xác suất hành động, entropy và critic của chín mô hình tại sáu bộ ảnh cố định, tổng cộng 54 dòng. Ở mốc 2.866 của bản Chi cũ, xác suất “phải + A + B” trên đường warp là 94,65%, còn “phải + A” trên đường cờ là 88,49%. Entropy tương ứng 0,247 và 0,416 nat. Lúc này hai ảnh đã khác nhau. Muốn so tác động của hai hành động cần xuất phát từ cùng một trạng thái như ở mục 1.

## 6. Nhóm đã sửa và kiểm tra những gì trong mã?

| Câu hỏi | Kiểm tra và kết quả | Ý nghĩa |
|---|---|---|
| Chấm giữa lúc học có làm đổi trọng số? | Trên CPU, seed 11, đổi từ 0 sang 1 lượt chấm. Bước 32 trùng cả 12 tensor. Đến bước 64, trước khi sửa có 12/12 tensor lệch, chênh tuyệt đối lớn nhất 0,00035143. Sau khi bọc đánh giá bằng `torch.random.fork_rng()`, lệch 0/12. | Chấm giữa kỳ từng đặt lại RNG của Torch, ảnh hưởng cả lấy mẫu hành động và xáo minibatch. Phép thử xác nhận sửa lỗi ở cấu hình nhỏ. |
| Cùng seed có chắc được cùng điểm xuất phát? | Trước sửa, A và C hoàn tất 136 và 133 lượt ngay trong 4.096 bước đầu, trước khi mạng cập nhật. Sau khi giữ bộ sinh NOOP riêng cho từng môi trường, A và bản thử C khớp 132/132 lượt đầu về chỉ số môi trường, NOOP, độ dài, x và trạng thái kết thúc. | Đã kiểm tra chuỗi NOOP trong các lượt train dài. Sau cập nhật, hai chính sách có thể đi khác đường. |
| Giới hạn thưởng có tác động đúng phần cần chặn? | Từ x = 3.159 sang 3.165 chỉ cộng 0,02. Lùi rồi trở lại không cộng lần hai. Đã kiểm tra nhảy quá 64 pixel, cờ sau trần và cắt đúng 150 bước. Tính lại qua wrapper trên hai quỹ đạo lệch dưới 0,0001 so với phép tính độc lập. | Giữ riêng kỷ lục x thật để xét kẹt và số pixel hợp lệ để trả thưởng. |
| Cắt vì kẹt có bị coi như kết thúc thật? | Với thưởng 1, γ = 0,5 và giá trị ảnh cuối 5, mục tiêu khi bị cắt là 3,5. Khi kết thúc thật là 1. Test kiểm việc dùng ảnh cuối và ngăn thưởng của lượt sau lan ngược. | Phân biệt `truncated` với `terminated` khi tính GAE. |
| Kết quả có tái hiện được? | Hai lần chạy thử 8.192 bước của A và C hoàn tất 253 và 260 lượt. Đã kiểm 34 checkpoint, 51 JSON và phát lại độc lập 55 lượt. Bản xuất từ Git qua **59/59 test**. | 55 lượt gồm hai bộ 20 của A11 và 1-1 γ = 0,90/0,90 seed 11, cùng lượt đầu của 15 bản khác. Đây là kiểm tra mẫu trên 1.020 lượt đã ghi. |

## 7. Các thí nghiệm trước đợt nghiên cứu 4-2

### 7.1. Ba checkpoint nhóm đã chọn cho bài nộp

| Màn | Nguồn | Bước | Chấm 20 lượt | Kiểm tra 100 lượt |
|---|---|---:|---:|---:|
| 1-1 | Cúc, seed 1 | 3.002.368 | 20/20 | 100/100 |
| 1-4 | Chi, chuyển giao và shaping, seed 2 | 3.002.368 | 20/20 | 100/100 |
| 2-4 | Hiền, chuyển giao rồi chạy tiếp, seed 1 | 3.002.368 | 20/20 | 98/100 |

Cả hai cột dùng seed 2026. Không cộng chúng thành 120 lượt độc lập. Màn 4-2 là thí nghiệm nghiên cứu bổ sung, chưa thay đổi ba lựa chọn trên.

### 7.2. Vì sao nhóm chọn các bản này?

- **1-1.** Ở 3M, Cúc và Chi dùng γ = 0,99 cùng đạt 20/20, Hiền và Linh dùng 0,90 cùng đạt 19/20. Chấm lại hai bản dẫn đầu được 100/100 và 98/100. Chọn Cúc làm nguồn chuyển giao. Đợt này khác ngân sách, seed và cách tách γ ở mục 4.
- **1-4.** Chi đạt 100/100 sau 3.002.368 bước, Linh đạt 100/100 sau 9.506.816 bước. Cúc đạt 98/100 sau 2.002.944, Hiền đạt 98/100 sau 5.001.216. Chọn Chi vì dùng ít bước hơn bản đồng hạng. Các lần học khác nhau nhiều yếu tố nên chưa tách được tác động riêng của shaping.
- **2-4.** Hiền đạt 8/20 ở 0,5M, 18/20 ở 1M, 17/20 ở 2M, 18/20 ở 2,5M và 20/20 ở 3M. Chấm 100 lượt cho thấy 88/100 ở 1M và 98/100 ở 3M. Tiếp tục học hữu ích trong lần chạy này, dù điểm từng mốc có dao động.

### 7.3. Chuyển giao, thay tham số và sàng lọc màn

| Thử nghiệm | Kết quả | Diễn giải |
|---|---|---|
| 1-4, cùng lịch 2M của Cúc | Chuyển giao so với từ đầu tại 0,5M, 1M, 1,5M, 2M lần lượt là 20–15, 17–18, 20–20, 20–20 cờ trên 20 lượt. Chấm 100 ở 2M được 97–98. | Có lợi thế sớm ở mốc 0,5M. Điểm cuối gần nhau, chưa có bằng chứng chuyển giao luôn tốt hơn. |
| 1-2, thay từng tham số ở 1M | Bản gốc, γ = 0,90 và lr = 0,0001 cùng 0/20 trên cả hai seed chấm 2026, 2027. Hệ số entropy 0,03 được 0/20 và 2/20. Chấm riêng 100 lượt seed 2026 được 5/100. | Tăng entropy có vài lượt thắng, nhưng hiệu suất vẫn thấp. |
| Sàng lọc màn thưởng, cùng mốc 1M, 100 lượt | 1-4 đạt 94, 6-1 đạt 88, 3-1 đạt 9, 1-2 đạt 5, 2-1 đạt 2, 5-2 đạt 0 cờ. | 1-4 đứng đầu sáu bản đã chấm theo giao thức này. |
| Sàng lọc buổi 5, 20 lượt | 2-4 Hiền 18, 4-2 Chi 0, 4-2 Hiền 1, 7-1 Hiền 4, 7-1 Linh 5, 8-1 Hiền 0 cờ. Linh học khoảng 2,5M, các bản kia khoảng 1M. | Chọn 2-4 để chạy tiếp cho bài nộp và 4-2 để nghiên cứu nguyên nhân thất bại. |

## 8. Bốn hướng cải tiến đề xuất ngày 21/12

**Câu hỏi trung tâm** — Khi một chính sách gần như bỏ qua một hành động, có cách nào phát hiện rằng hành động ấy sẽ tăng cơ hội thắng, rồi giúp mạng tự lựa chọn tốt hơn khi chỉ nhìn ảnh?

### Hướng 1 · Đo tầm quan trọng của từng quyết định

**Ưu tiên đầu tiên.** Dùng checkpoint đã có. Chọn trước các trạng thái từ nhiều lượt, gồm cả đoạn dễ, đoạn nhảy và đoạn từng phân kỳ. Lấy mẫu ngẫu nhiên theo lượt bên cạnh các ca nổi bật để giảm thiên lệch. Tách tập tìm giả thuyết và tập xác nhận theo lượt, seed và nếu có thể theo checkpoint. Ba ca ở mục 1 chỉ dùng để phát triển phương pháp.

1. Tại trạng thái s, lưu giả lập, bộ đệm bốn ảnh, trạng thái wrapper, số bước còn lại và RNG. Nếu chưa sao chép an toàn được, phát lại chuỗi hành động từ đầu. Kiểm tra nhánh không can thiệp khớp ảnh, hành động và kết quả gốc.
2. Thử cả bảy lựa chọn gồm thả nút, phải, phải + A, phải + B, phải + A + B, A và trái. Chỉ ép hành động đầu rồi trả quyền cho cùng chính sách. Dùng chung danh sách seed tiếp diễn giữa các nhánh, lặp nhiều lần và lưu mọi kết quả.
3. Ước lượng q(s,a) bằng tỷ lệ lấy cờ sau khi ép a ở s. Mỗi lần chạy tới cuối hoặc cùng giới hạn bước còn lại. Nếu chỉ thử một đoạn ngắn, báo cáo tiến độ đoạn đó riêng.
4. Đo các đại lượng dưới đây và vẽ từng trạng thái thành một điểm trên đồ thị entropy và mức mất cơ hội thắng. Ghi rõ số lần lặp và độ bất định theo lượt gốc.

| Đại lượng | Cách tính đề xuất | Ý nghĩa |
|---|---|---|
| Entropy H | −Σ π(a tại s) ln π(a tại s) | Phân phối hành động tập trung đến đâu? |
| Độ quan trọng D | max q(s,a) − min q(s,a) | Chọn hành động khác có thể làm xác suất thắng chênh bao nhiêu? |
| Mức mất cơ hội R, hay regret | max q(s,a) − Σ π(a tại s) q(s,a) | Chính sách hiện tại mất bao nhiêu cơ hội thắng so với phương án tốt nhất đã thử? |

Để tránh phóng đại R khi lấy giá trị lớn nhất trong bảy ước lượng nhiễu, chọn hành động tốt nhất trên một nhóm lần lặp, rồi đo lại lợi thế của nó trên nhóm độc lập. So sánh khả năng phát hiện trạng thái R cao bằng entropy thấp, entropy cao và chọn ngẫu nhiên với cùng số trạng thái.

**Điều có thể bác bỏ giả thuyết.** Nếu những hành động hiếm chỉ cứu được một chuỗi ngẫu nhiên, hoặc entropy thấp không tìm được nhiều trạng thái R cao hơn chọn ngẫu nhiên, nhóm cần báo cáo điều đó. Xác suất của một nút nhỏ cũng chưa đủ để kết luận entropy toàn phân phối thấp.

### Hướng 2 · Dùng kết quả thử nhánh để cải tiến PPO

Chỉ chuyển sang bước này nếu hướng 1 tìm được lợi thế lặp lại. Dùng các nhánh trong dữ liệu train để ước lượng phân phối mục tiêu ưu tiên hành động có xác suất thắng cao. Giảm trọng số hoặc bỏ qua những trạng thái có ước lượng quá nhiễu.

- Đề xuất tối thiểu hóa **L = L_PPO + λ_aux × L_aux**. L_aux có thể là cross-entropy giữa phân phối mục tiêu và đầu ra actor. Thử λ_aux = 0 để xác nhận khôi phục PPO gốc.
- Giữ rollout do chính sách thu thập cho phần PPO chuẩn. Tách mẫu bị ép hành động sang loss phụ để tránh coi dữ liệu can thiệp là mẫu do chính sách tự sinh.
- Đối chứng bốn phương án gồm PPO gốc, PPO tăng entropy, PPO phân nhánh ở trạng thái ngẫu nhiên và PPO phân nhánh ở trạng thái quan trọng. Hai phương án cuối dùng cùng loss phụ và ngân sách phân nhánh.
- Cộng cả bước mô phỏng bổ sung và chi phí phát lại. Giữ cùng nguồn khởi tạo, bộ seed và tổng ngân sách bước. Báo cáo thêm thời gian thực, số bước tới mốc 80%, cờ trên từng seed và tỷ lệ vào warp.
- Chấm cuối trên các seed giữ riêng. Mạng chỉ nhận ảnh và tự chơi. Không dùng luật ép nút, tọa độ hoặc quyền xem trước tương lai khi chấm.

**Tiêu chí quyết định.** Chỉ kết luận việc chọn trạng thái có ích nếu vượt phương án chọn ngẫu nhiên trên các seed độc lập với chi phí tương đương. Nếu chỉ hơn PPO gốc, cần kiểm tra lợi ích đến từ dữ liệu bổ sung hay cách chọn trạng thái.

### Hướng 3 · Can thiệp vào 512 đặc trưng của mạng

Ghi kích hoạt ở lớp 512 chiều trước actor và critic. Dùng một tập lượt để tìm các đặc trưng phân biệt hai đường. Trên tập giữ riêng, lần lượt đặt về 0 từng đặc trưng hoặc nhóm nhỏ, rồi đo thay đổi phân phối hành động, dự báo critic và số cờ. So với nhiều nhóm ngẫu nhiên cùng kích thước và mức kích hoạt tương đương.

Nếu nhóm đã chọn gây thay đổi nhất quán hơn đối chứng, có bằng chứng về độ nhạy với các đặc trưng đó. Chưa thể gán một chức năng cố định như “neuron nhảy” chỉ từ tương quan.

### Hướng 4 · Hoán đổi bộ mã hóa ảnh và đầu actor

B11 và C11 có cùng kiến trúc, cùng nguồn chuyển giao, khác xa về tỷ lệ thắng. Thử bốn tổ hợp sau trên cùng bộ seed.

| Bộ mã hóa ảnh | Actor | Critic giữ cùng bộ mã hóa | Mục đích |
|---|---|---|---|
| B11 | B11 | B11 | Mốc gốc B11 |
| C11 | C11 | C11 | Mốc gốc C11 |
| B11 | C11 | B11 | Kiểm tra actor C11 trên đặc trưng B11 |
| C11 | B11 | C11 | Kiểm tra actor B11 trên đặc trưng C11 |

Chấm trực tiếp trước, sau đó nếu cần thì đóng băng bộ mã hóa và chỉ học lại actor, hoặc làm ngược lại với cùng ngân sách. Critic không trực tiếp chọn hành động lúc chấm. Hai phần đã thích nghi cùng nhau, nên ghép thất bại có thể do biểu diễn không tương thích. Cần đối chứng trước khi quy lỗi cho một phần mạng.

## 9. Phân công đề xuất ban đầu ngày 21/12

| Thành viên | Việc làm trước | Sản phẩm để cả nhóm kiểm tra |
|---|---|---|
| Hiền | Xây dựng phát lại hoặc khôi phục trạng thái, thử đủ bảy hành động với cùng RNG | Script, kiểm tra nhánh gốc và bảng kết quả từng lần thử |
| Cúc | Chốt cách chọn mẫu, seed kiểm chứng, entropy, D, R và cách tính chi phí | Bảng đối chứng, đồ thị độ bất định, kết luận theo seed |
| Chi | Thiết kế loss phụ và đối chứng với PPO gốc, xác minh λ_aux = 0 | Mã, test và cấu hình so sánh cùng ngân sách |
| Linh | Trình bày các nhánh tương lai, đo kích hoạt và chuẩn bị phép ghép mạng | Demo, biểu đồ trước và sau can thiệp, nhóm đối chứng ngẫu nhiên |

**Trình tự thực hiện**

1. Tái hiện ba ca đã có và xác nhận nhánh gốc khớp trước khi đổi nút.
2. Thử bảy hành động trên mẫu thăm dò. Đo chi phí mỗi nhánh trước khi chốt quy mô.
3. Khóa cách chọn trạng thái, số lần lặp và tiêu chí đánh giá. Kiểm chứng trên các lượt và seed chưa dùng để lựa chọn.
4. Nếu lợi thế lặp lại, huấn luyện bốn đối chứng ở hướng 2. Nếu chưa lặp lại, ưu tiên giải thích bằng hướng 3–4 và báo cáo giới hạn.
5. Tổng hợp cả kết quả thuận và nghịch, chuẩn bị báo cáo và tập demo.

**Gợi ý mở đầu buổi bảo vệ.** Mở B11 trong demo, dừng tại bước 189 và cho lớp đoán điều gì xảy ra nếu thả hết nút. Chuyển sang “Sau 10 bước”, rồi mở kết quả. Tiếp theo dùng lượt 21 của Chi để cho thấy đổi một quyết định cũng có thể làm mất cờ. Kết thúc bằng câu hỏi về xác suất thắng qua nhiều lần lặp. Đây là điểm nối giữa bằng chứng đã có và nghiên cứu tiếp theo.

## 10. Tăng khám phá đúng lúc có giúp Mario lấy cờ?

Ở màn 4-2, mô hình của Linh dự đoán mức quan trọng u(s) từ ảnh. Nhóm dùng β(s) = 0,003 + 0,027 × u(s) để khuyến khích PPO thử nhiều hành động hơn khi u(s) cao. Nhánh xáo giữ các giá trị β trong từng đợt nhưng đổi ngẫu nhiên trạng thái nhận chúng. Nhánh này giúp kiểm tra lợi ích của việc gán β **đúng lúc**.

Từ cùng checkpoint C11 ở bước 503.808, nhóm chạy ba cấu hình với ba seed train 711, 712, 713. Mỗi lượt có 8.192 bước học mới. Mỗi cách chấm dùng lại 9 checkpoint, 20 lượt mỗi checkpoint, cùng số bước chờ đầu lượt.

| Cách chấm validation | β cố định 0,01 | β(s) | β xáo | β(s) so với cố định |
|---|---:|---:|---:|---:|
| Bộ chấm gốc, đặt seed một lần | 27/60 | 19/60 | 17/60 | −13,3 điểm phần trăm |
| Kiểm tra bổ sung, đặt lại seed mỗi lượt | 21/60 | 28/60 | 23/60 | +11,7 điểm phần trăm |

**Vì sao có thể đảo thứ hạng?** Bộ chấm gốc lấy mẫu hành động liên tục. Nếu một mạng kết thúc lượt sớm, lượt tiếp theo của mạng đó có thể dùng đoạn khác của chuỗi số ngẫu nhiên. Khi đặt lại seed đầu mỗi lượt, sự phụ thuộc này biến mất và chuỗi lấy mẫu cũng thay đổi. Phép thử bổ sung được thực hiện sau khi thấy bảng đầu. Giữ riêng hai kết quả, chưa chọn được cấu hình thắng ổn định.

**Phân biệt rủi ro và cơ hội cải thiện.** Trên A11 và A33, nhóm thu thêm 3.220 nhánh ở 46 trạng thái. Trong 13 trạng thái mà chênh lệch giữa nút tốt nhất và tệ nhất đạt ít nhất 50 điểm phần trăm, chỉ 2 trạng thái có lợi ích ước tính R_cv trên 1 điểm phần trăm. Mario có thể đã biết tránh nút nguy hiểm. Đây là kết quả can thiệp một bước, chưa giải thích được vì sao PPO thắng hay thua khi đổi β.

**Bước tiếp theo** — Cúc chấm mù một lần theo giao thức. Chi đối chiếu bản tích hợp với pilot. Hiền và Chi so sánh trên nhiều seed chấm đã định trước. Linh phân tích các trường hợp dự đoán rủi ro cao nhưng dư địa cải thiện thấp. Xem [kết quả theo seed và khoảng bất định](../results/ppo-adaptive/hien-v2/wave2/results/README.md) cùng [kế hoạch PPO tự điều chỉnh](ke-hoach-phan-cong-ppo-tu-dieu-chinh.md).

## Phụ lục · Dữ liệu và cách kiểm tra

Các liên kết dưới đây trỏ tới phiên bản [`59ee88f`](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101) để số liệu không thay đổi khi nhóm cập nhật nhánh chính. Người đọc cần quyền truy cập repo nếu repo đang riêng tư.

| Nội dung | Nguồn |
|---|---|
| Kế hoạch và kiểm định | [Kế hoạch gốc](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/ke-hoach-thuc-nghiem-ppo.md) · [Giao thức và hash](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/protocol.json) · [Biên bản kiểm tra](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/REVIEW-RESULT.md) |
| Màn 4-2 | [9 bản và 6 cặp](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/RESULTS.md) · [Từng seed](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/summary-42.csv) · [Chênh lệch](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/paired.csv) · [Tổng thưởng](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/decomposition.csv) · [100 lượt cũ](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/hien-4-2-replay-20261220) |
| Màn 1-1 và độ nhạy ảnh | [8 bản gamma](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/summary-gamma.csv) · [8 cặp](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/gamma-pairs.csv) · [Lịch sử ảnh 1-4](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/motion-summary.csv) · [54 phép đo 4-2](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/ppo-team-20261220/actions-all.csv) |
| Các vòng chọn bản | [1-1](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/so-sanh-1-1-100-luot) · [1-4](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/so-sanh-1-4-bon-nguoi-100-luot-20261204) · [Chuyển giao và từ đầu](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/so-sanh-chuyen-giao-tu-dau-1-4) · [2-4](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/runs/2-4) |
| Các màn đã thử | [Thay tham số 1-2](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/runs/1-2/hien-ablation-20261129/summary.json) · [Sàng lọc 100 lượt](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/so-sanh-man-thuong-100-luot-20261129) · [Buổi 5](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/so-sanh-buoi5-20261206) · [Chạy trực tiếp trên 4-2](https://github.com/studie-e/Mario-and-Peaches/tree/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/results/chi-4-2-baseline-20261206) |
| Cài đặt và bài nộp | [README dự án](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/README.md) · [Kiểm tra bản nộp](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/validation/submission_check.json) · [Mã huấn luyện](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/mario_ppo/train.py) · [Bộ chấm](https://github.com/studie-e/Mario-and-Peaches/blob/59ee88fe7052ddb5cd8ea4f05dda9f0e78541101/mario_ppo/evaluate.py) |

**Bằng chứng riêng cho mục 1.** Thử nghiệm đổi một quyết định diễn ra sau commit trên. Bản ZIP đi kèm tài liệu có `mot-quyet-dinh.html`, các CSV gốc và can thiệp, cùng hai script Python. Giải nén rồi mở HTML trong trình duyệt để xem cả ba tình huống ngoại tuyến. Bản HTML dùng tọa độ thực, hiển thị 55 bước quanh can thiệp và kết quả cuối. Các CSV chiều cao của Chi chỉ bao phủ đoạn cần quan sát, tệp `trace-*.csv` ghi đủ lượt gốc.

**Tái hiện bằng mã.** Trong Ubuntu, với repo ở phiên bản trên và môi trường dự án đã cài phụ thuộc, chạy từ gốc repo. Để chạy hai lệnh cuối, chép hai tệp Python trong ZIP vào `tmp/pdfs/` của bản sao dùng để thử. Các script ghi CSV ở thư mục chứa script. Checkpoint nằm trong repo, không kèm ZIP.

```bash
python -m scripts.ppo_review --published
python -m pytest -q tests
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tmp/pdfs/one_decision_42.py
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tmp/pdfs/chi_decisions_42.py
```

Khi tái hiện, ưu tiên đối chiếu hành động gốc và quan sát trước can thiệp. Nếu chuỗi gốc lệch, kiểm tra phiên bản Torch, môi trường và thứ tự lấy mẫu trước khi so kết quả. Giữ dữ liệu chẩn đoán tách biệt với các JSON chấm gốc.
