# Mario học cách nhảy như thế nào? · PPO từ điểm ảnh · Nhóm 10

13 slide, 10 phút kể cả demo. Dòng in nghiêng là lời dẫn hoặc thao tác khi trình bày. [Báo cáo thực nghiệm](../nop-bai/bao-cao.pdf) · [Barem](https://github.com/studie-e/Mario-and-Peaches/blob/a7658b582e84054d4bb3e871fcb6df9e7892970c/de-bai.md)

## Mở đầu

### 1. Một cú nhảy đúng lúc được học từ tín hiệu nào? · Hiền · 0:20

Mario chỉ nhìn thấy những khung hình. Đến khi rơi xuống hố, nút nhảy đáng lẽ phải được bấm từ vài bước trước. Làm sao mô hình biết quyết định nào cần thay đổi?

**Ảnh → chọn hành động → nhận phần thưởng → ước lượng lợi thế → cập nhật xác suất hành động.**

*Theo một cú nhảy qua vòng học này, rồi xem điều gì xảy ra khi đem chính sách đã học từ đồng bằng 1-1 sang lâu đài 1-4 và 2-4.*

### 2. Mục lục · Hiền · 0:15

| Phần | Nội dung | Slide |
|---|---|---|
| I | Cách Mario học từ điểm ảnh | 3–6 |
| II | Thí nghiệm về hệ số chiết khấu và chuyển giao | 7–8 |
| III | Phân tích thất bại và huấn luyện tiếp | 9–11 |
| IV | Đánh giá, demo và kết luận | 12–13 |

*Nhóm bắt đầu từ cách Mario học một cú nhảy, rồi so sánh hai cách huấn luyện. Các lượt thua giúp giải thích vì sao nhóm sửa phần thưởng và chọn checkpoint đem đi đánh giá.*

## Phần I. Cách Mario học từ điểm ảnh

### 3. Biến ảnh màn hình thành quan sát có chuyển động · Hiền · 0:40

- **Một quyết định kéo dài tối đa 4 khung hình.** Wrapper cộng phần thưởng trong khoảng đó và lấy cực đại từng pixel của hai khung cuối để giảm hiện tượng nhân vật nhấp nháy.
- **Bốn ảnh xám 84 × 84 xếp theo thời gian.** Cùng một độ cao có thể là lúc Mario bay lên hoặc rơi xuống. Vị trí qua các ảnh giúp phân biệt hai tình huống.
- **Hai luồng dữ liệu riêng.** CNN nhận ảnh. Tín hiệu tiến ngang, thời gian, chết, xu và hạ địch được gộp thành phần thưởng theo trọng số (1, 1, 2, 0,05, 0,05).

*Minh họa bằng bốn khung liên tiếp của một cú nhảy. Mỗi 30 pixel tiến ngang đóng góp khoảng 1 đơn vị thưởng trước khi cộng các thành phần khác. Đây là lý do lợi tức khoảng 101 dù tọa độ cuối khoảng 3.161. Đầu vào khi chọn nút vẫn chỉ là ảnh.* [Mã wrapper](../mario_ppo/wrappers.py)

### 4. Cùng nhìn một mép vực, actor và critic trả lời hai câu khác nhau · Linh · 0:40

**4 × 84 × 84 → CNN ba lớp (32, 64, 64 kênh) → 512 đặc trưng chung → hai đầu ra**

| Đầu ra | Khi Mario đứng trước vực |
|---|---|
| Actor · 7 logits | Gán xác suất cho bảy hành động rồi lấy mẫu một hành động. |
| Critic · một số V(s) | Ước lượng tổng phần thưởng tương lai có chiết khấu nếu tiếp tục theo chính sách hiện tại. |

*Đầu actor khởi tạo với gain 0,01 nên xác suất ban đầu gần đều. Với 7 hành động, entropy cực đại là ln(7) ≈ 1,95. Giá trị khoảng 1,94 ở đầu lượt học từ đầu vì thế có ý nghĩa cụ thể.* [Mạng actor–critic](../mario_ppo/model.py)

### 5. GAE gán lợi thế cho cú nhảy trước khi Mario rơi · Cúc · 1:05

**Sai số một bước:** δₜ = rₜ + γVₖế − V(sₜ). Nếu kết quả tệ hơn dự báo, δₜ âm. GAE cộng dồn các sai số về những bước trước với trọng số giảm theo γλ.

| Sau bước vừa đi | Vₖế lấy ở đâu? | Truy hồi lợi thế |
|---|---|---|
| Lượt còn tiếp | Critic ở quan sát kế tiếp | Tiếp tục trong cùng lượt |
| Chết hoặc chạm đích | 0 | Dừng |
| Lượt bị cắt vì kẹt | Critic ở **ảnh cuối trước reset** | Dừng |

*Ví dụ minh họa: cho r = 0, V(s) = 2 và γ = 0,99. Nếu Mario chết, δ = −2. Nếu chỉ bị cắt và ảnh cuối còn giá trị 3, δ = +0,97. Gộp hai loại kết thúc sẽ đổi cả dấu tín hiệu học. Ở biên 256 bước, nếu game còn tiếp thì nhóm cũng dùng critic để ước lượng phần tương lai.* [Hàm compute_gae](../mario_ppo/ppo.py)

### 6. Một vòng cập nhật PPO của nhóm · Chi · 1:00

**16 môi trường × 256 bước → 4.096 mẫu → 8 minibatch × 4 epoch → chính sách mới**

| Giai đoạn | Nhóm thực hiện |
|---|---|
| Thu dữ liệu | Lưu hành động đã chọn, log xác suất theo chính sách cũ và giá trị critic dự báo. |
| Cập nhật actor | Dùng lợi thế từ GAE ở slide 5. Tỉ số xác suất mới/cũ cho biết chính sách đã thay đổi bao nhiêu đối với hành động đã chọn. PPO dùng ngưỡng clip 0,2 trong hàm mục tiêu. |
| Cập nhật critic | Học dự báo mục tiêu **giá trị cũ + lợi thế GAE chưa chuẩn hóa**. Actor dùng lợi thế đã chuẩn hóa theo minibatch. |

*Lời nói: “Nhóm dùng lại cùng 4.096 mẫu qua bốn epoch. Trong lúc mạng thay đổi, xác suất ghi khi thu dữ liệu vẫn cố định để làm mốc so sánh. Nhóm theo dõi hai chỉ số: clipfrac cho biết bao nhiêu phần trăm mẫu có tỉ số ra ngoài dải 0,8–1,2; approx KL cho biết mức dịch chuyển trung bình của chính sách. Ở màn 2-4, cả hai cùng tăng khi lịch tốc độ học đổi sau resume. Nhóm sẽ quay lại điểm này ở slide 11.”* [Mã cập nhật PPO](../mario_ppo/ppo.py)

## Phần II. Thí nghiệm về hệ số chiết khấu và chuyển giao

### 7. Màn 1-1: γ ảnh hưởng thế nào đến việc học? · Linh · 0:45

**γ cho biết Mario coi trọng phần thưởng tương lai đến đâu.** Với γ = 0,99, phần thưởng nhận muộn có trọng lượng lớn hơn so với γ = 0,90.

| Sau khi đổi γ | γ = 0,90 | γ = 0,99 |
|---|---:|---:|
| Số bước để lần đầu đạt 80% thắng khi train | 0,75–0,96 triệu | 1,41–2,07 triệu |
| Số lượt thắng khi chấm ở mốc 3 triệu bước | 19/20 | 20/20 |

**γ = 0,90 đạt mốc 80% sớm hơn ở cả hai seed train. Khi chấm cuối, γ = 0,99 thắng thêm một lượt trên mỗi seed.**

*Lời nói: “Nhóm giữ cùng ngân sách 3 triệu bước và chạy mỗi cấu hình với hai seed. Đọc hàng đầu từ trái sang phải: cả hai bản 0,90 đều vượt mốc 80% trước một triệu bước. Hàng dưới là bài chấm riêng ở cuối quá trình với seed 2026. Kết quả giúp nhóm chọn bản 0,99 của Cúc làm nguồn chuyển giao, nhưng chênh một lượt thắng còn nhỏ.”* [Đường học 1-1](../figures/bao-cao/gamma-rut-gon.png)

### 8. Chuyển giao sang lâu đài mang theo cả thói quen cũ · Cúc · 0:55

Nhóm chọn 1-4 vì đã có nhiều mức ngân sách và một cặp đối chứng ở mỗi mức 1M, 2M. Sang màn mới, nhóm sao chép trọng số 1-1, tạo optimizer mới và đưa bước về 0. Đối chứng khởi tạo ngẫu nhiên dùng cùng seed, phần thưởng và lịch train trong từng cặp.

| Cặp 2 triệu bước | Từ mô hình 1-1 | Học từ đầu |
|---|---:|---:|
| Entropy / approx KL ở cập nhật đầu | 0,40 / 0,145 | 1,94 / 0,007 |
| Bước đầu đạt x trung bình ≥ 2.000 | 164.000 | 213.000 |
| Chạm đích ở phép chấm cuối | 97/100 | 98/100 |

*Bản chuyển giao đã tập trung vào một số hành động. KL ban đầu cao và entropy sau đó tăng đến khoảng 0,9 cho thấy nó đang điều chỉnh cách chơi. Lợi thế đo được là đi sâu sớm hơn: 49.000 bước ở cặp 2 triệu và 95.000 ở cặp 1 triệu. Kết quả thắng cuối hai cặp đổi thứ tự.* [Đường học chuyển giao](../figures/bao-cao/chuyen-giao-2m.png)

## Phần III. Phân tích thất bại và huấn luyện tiếp

### 9. Từ cụm chết sát rìu đến cách sửa phần thưởng · Chi · 0:55

**Chẩn đoán 1-4:** 5 trong 6 lượt thua của bản cơ sở dừng tại x = 2.231–2.233, ngay trước rìu. Một số lượt ở checkpoint sớm kéo dài hơn 1.450 bước.

| Hành vi muốn học | Tín hiệu thêm vào lúc train |
|---|---|
| Tiến qua chướng ngại | +0,01/pixel vượt kỷ lục x của chính lượt đó. Đi lùi rồi quay lại cùng vị trí chỉ nhận thưởng lần đầu. |
| Kết thúc màn | +10 khi game báo lấy cờ/rìu. |
| Thoát trạng thái kẹt | Phạt 0,05/bước sau 30 bước không tiến. Cắt lượt sau 150 bước, dùng quy tắc GAE ở slide 5. |

*Chiếu ba khung hình lượt 18. Ở bước 184 Mario đang trên không, đến bước 192 Mario và Bowser chồng hình ngay trước rìu. Lượt chơi kết thúc ở bước 193. Khi tắt shaping để chấm, bản Chi hoàn thành cả 100 lượt trong 189–190 bước/lượt. Nhóm chọn bản 3 triệu bước vì hòa bản Linh 9,5 triệu bước. So với baseline, cả seed và ngân sách đều thay đổi nên chưa tách được hiệu ứng riêng của shaping.* [Ba khung hình lượt thua 1-4](../figures/bao-cao/that-bai-1-4.png)

### 10. Ở 4-2, đi xa hơn có thể đưa Mario ra khỏi đường về đích · Chi · 0:55

**Cờ ở x = 3.161. Warp zone ở x = 3.518–3.569.** Với thưởng theo kỷ lục x, rẽ nhánh phụ vẫn có thể tiếp tục sinh thưởng.

- Checkpoint 1 triệu bước: **56/100** lượt vào warp zone rồi hết giờ. Chỉ **6/100** chạm cờ.
- Cuối lượt train dài hơn, x trung bình lên khoảng 3.520 trong khi tỉ lệ chạm cờ trong log về 0. Điểm cuối log ở bước 3.325.952, còn kết quả 6/100 thuộc checkpoint 1.003.520.
- Đối chứng cần chạy tiếp: giữ nguyên trọng số nguồn, seed và ngân sách, so sánh thưởng cơ sở, thêm thưởng tiến độ và ngừng cộng thưởng tiến độ sau x = 3.161. Bản cơ sở cũng đã thưởng cho tiến ngang. So sánh cả tỉ lệ vào warp zone và tỉ lệ về đích.

*Chiếu [phân bố vị trí kết thúc](../figures/bao-cao/vi-tri-ket-thuc-phan-bien.png). Cụm xa nhất bên phải là các lượt hết giờ. Đây là bằng chứng về sự lệch mục tiêu và là lý do để kiểm tra giả thuyết về shaping.*

### 11. Màn 2-4 đã vượt ngưỡng ở 1M. Vì sao train tiếp? · Hiền · 0:50

1. **Bản 1M đã đạt 18/20.** Khi kiểm tra 100 lượt, còn 12 lượt thua. Trong phân bố x, 3 lượt dừng trước x = 800 và 3 lượt tới x = 2.147–2.237. Nhóm train tiếp để tăng độ ổn định. [Phân bố đủ 100 lượt](../figures/bao-cao/phan-bo-2-4.png)
2. **Tiếp tục cùng màn:** giữ trạng thái optimizer, đổi tổng ngân sách thành 3 triệu. Với lịch tuyến tính, tốc độ học bật từ khoảng **1,4 × 10⁻⁷ lên 1,66 × 10⁻⁴**. KL và clipfrac cùng tăng ngay ở điểm nối.
3. **Khôi phục sau gián đoạn:** quay về checkpoint 1.503.232. Khi ghép log, chỉ giữ một bản cho 73.728 bước được chạy lại.

*Chỉ vào vạch 1 triệu trên [đường học 2-4](../figures/bao-cao/2-4-duong-cong.png). Kết quả tăng từ 88 lên 98 lần thắng trên 100 lượt. Thí nghiệm này thay cả số bước lẫn lịch tốc độ học, nên muốn tách hai tác động phải chạy thêm đối chứng.*

## Phần IV. Đánh giá, demo và kết luận

### 12. Khi tắt các mẹo huấn luyện, kỹ năng còn giữ được không? · Hiền · 1:05

| Chuỗi trọng số đã chọn | Seed 2026 · chính thức | Seed 2026 · bổ sung | Seed 7 · mới |
|---|---:|---:|---:|
| Cúc · 1-1 · học từ ảnh | 20/20 | 100/100 | **18/20** |
| → Chi · 1-4 · shaping trong train | 20/20 | 100/100 | **20/20** |
| → Hiền · 2-4 · thưởng cơ sở | 20/20 | 98/100 | **20/20** |

Sau khi chốt checkpoint, chỉ đổi seed đánh giá sang 7. Cả ba vẫn vượt ngưỡng, riêng 1-1 giảm hai lượt thắng. Mỗi lượt chờ ngẫu nhiên 0–30 bước đầu lượt, lấy mẫu hành động từ chính sách và tắt shaping lẫn chuẩn hóa reward. Ngưỡng theo đề là 16/20. Màn 2-4 nằm ngoài danh sách, dùng cho phần điểm thưởng.

*Chiếu 20–25 giây cuối [video 2-4](../nop-bai/danh-gia/2-4.mp4). Dừng ở khung Mario chạm rìu: đây là sự kiện game dùng để chấm. Mỗi checkpoint ở bước 3.002.368, thời gian ước tính khoảng 6 giờ/màn với cấu hình 16 môi trường và 2 luồng Torch.* [Kết quả từng lượt](../nop-bai/danh-gia/)

### 13. Ba quyết định kỹ thuật nhóm có thể bảo vệ · Cúc · 0:35

- **Cài đặt:** dùng ảnh cuối khi bootstrap lượt bị cắt, giữ mục tiêu critic theo lợi thế thô và chặn lan truyền GAE qua lần reset. Bộ kiểm tra toàn dự án đạt 39/39.
- **Thực nghiệm:** đo cả tốc độ đạt mốc và tỉ lệ thắng cuối. Trên 1-4, chính sách chuyển giao đi sâu sớm hơn trong cả hai cặp ngân sách.
- **Thiết kế thưởng:** kiểm tra xem hành vi được thưởng có đưa Mario tới đích thật hay không. Màn 4-2 cho nhóm một tình huống cụ thể để thiết kế phép đối chứng tiếp theo.

*Phân công hỏi đáp: Hiền phụ trách wrapper, resume và tái tạo kết quả. Linh phụ trách CNN, γ và đường học. Cúc phụ trách GAE, critic và đối chứng chuyển giao. Chi phụ trách cập nhật PPO, shaping và chẩn đoán thất bại.*
