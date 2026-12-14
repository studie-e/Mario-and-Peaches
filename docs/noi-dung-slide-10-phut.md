# PPO cho Super Mario Bros. · Nhóm 10

Nội dung chiếu cho 10 phút, gồm cả demo. Mỗi mục dưới đây là một slide. Dòng in nghiêng dành cho người nói hoặc người dựng slide. [Báo cáo của nhóm](report_rl.pdf) · [Barem, mục 5–6](../de-bai.md)

## 1. Mario có thể học vượt ba màn chỉ từ hình ảnh? · Hiền · 0:25

**1-1 → 1-4 → 2-4**  
Học chạy và nhảy → vượt lâu đài → dùng lại kỹ năng ở lâu đài mới.

Ba mô hình đều về đích **20/20 lượt** trong bài chấm chuẩn. Nhóm kiểm tra thêm 100 lượt để chọn mô hình và tìm xem Mario còn mắc lỗi ở đâu.

## 2. Thế nào là vượt màn? · Hiền · 0:35

- Mỗi lượt chỉ tính một lần thắng khi game báo Mario đã lấy cờ hoặc chạm rìu. Ngưỡng đạt là **16/20 lượt**.
- Dùng chung seed 2026, bắt đầu sau 0–30 bước chờ ngẫu nhiên. Mario lấy mẫu hành động, tắt mọi phần thưởng phụ khi chấm.
- **1-1** là màn bắt buộc (25 điểm), **1-4** là màn chọn trong danh sách (15 điểm), **2-4** là màn ngoài danh sách (tối đa +10).

*Phân biệt ba con số sẽ xuất hiện: 5 lượt để theo dõi giữa lúc train, 20 lượt để chấm theo đề, 100 lượt để kiểm tra bổ sung.*

## 3. Từ điểm ảnh đến một cú nhảy · Linh · 0:50

**Ảnh màu → 4 ảnh xám 84 × 84 → mạng CNN → 7 hành động**

- Lặp một hành động tối đa 4 khung hình. Ghép các ảnh liên tiếp giúp mạng nhận ra Mario đang đi lên hay rơi xuống.
- Hai đầu ra dùng chung CNN. Actor chọn hành động, critic ước lượng phần thưởng còn có thể nhận.
- GAE ước lượng hành động vừa chọn tốt hơn kỳ vọng bao nhiêu. PPO dùng ước lượng này để cập nhật, với ngưỡng cắt 0,2 giúp hạn chế thay đổi chính sách quá mạnh.

## 4. Nhóm tự cài gì và kiểm tra ra sao? · Hiền · 0:45

| Phần tự cài | Bằng chứng kiểm tra |
|---|---:|
| Tiền xử lý ảnh và gộp phần thưởng | 7/7 |
| Mạng actor–critic | 5/5 |
| Ước lượng lợi thế GAE | 8/8 |
| Hàm mất mát và cập nhật PPO | 10/10 |
| Chạy toàn quy trình, shaping và vẽ đồ thị | 9/9 |
| **Tổng** | **39/39** |

*Một lỗi dễ mắc: khi lượt bị cắt vì đứng yên, GAE vẫn cần ước lượng giá trị từ ảnh cuối. Nếu dùng ảnh sau khi game tự reset, kết quả của hai lượt sẽ bị trộn. Khi Mario chết hoặc thắng, giá trị tương lai bằng 0.*

## 5. Màn 1-1 học nhanh lúc nào? · Linh · 0:55

- Trên CPU, 16 môi trường × 256 bước tạo **4.096 mẫu/cập nhật**, dùng 2 luồng Torch. Ba mô hình cuối đều ở bước 3.002.368, mỗi màn mất khoảng 6 giờ theo log.
- Đầu quá trình, γ = 0,9 đi xa và chạm cờ sớm hơn. Đến 2,5–3 triệu bước, cả bốn lượt đều gần trần.
- Khi lợi tức, vị trí và tỉ lệ thắng tăng, entropy giảm từ khoảng 1,94 xuống 0,62–0,76: Mario dần tập trung vào một số hành động. Cuối lịch giảm tốc độ học, KL và tỉ lệ cập nhật bị cắt cũng về gần 0.

*Chiếu [sáu đường chẩn đoán theo bước](../figures/so-sanh-gamma-1-1.png). Chỉ vào giai đoạn đầu rồi cuối đường cong; điểm chấm độc lập nằm ở slide tiếp theo.*

## 6. Nhìn xa hơn có giúp Mario thắng? · Linh · 0:45

γ lớn khiến phần thưởng ở tương lai có trọng lượng cao hơn. Nhóm đổi γ, giữ cùng cấu hình và ngân sách 3 triệu bước, lặp với hai seed train.

| γ | Seed 1 | Seed 2 |
|---|---:|---:|
| 0,90 | Hiền · 19/20 | Linh · 19/20 |
| 0,99 | Cúc · 20/20 | Chi · 20/20 |

**Quyết định:** chọn bản 1-1 của Cúc làm nguồn chuyển giao sau khi đạt **100/100**. Mức chênh một lượt thắng trên mỗi seed chỉ đủ để ưu tiên cấu hình trong thí nghiệm này.

## 7. Sang 1-4, kinh nghiệm từ 1-1 giúp được bao nhiêu? · Cúc · 1:00

Giữ cùng seed train, phần thưởng cơ sở và ngân sách trong từng cặp. Chỉ đổi điểm xuất phát: dùng trọng số 1-1 hoặc học từ đầu.

| Ngân sách | Bước đầu đạt x trung bình ≥ 2.000, chuyển giao / từ đầu | Thắng trong 100 lượt, chuyển giao / từ đầu |
|---|---:|---:|
| 1 triệu | 143.000 / 238.000 | 94 / 91 |
| 2 triệu | 164.000 / 213.000 | 97 / 98 |

**Mario đi sâu vào lâu đài sớm hơn 49.000–95.000 bước.** Kết quả thắng cuối đổi thứ tự giữa hai ngân sách. Mỗi cặp mới có một seed train.

*Dùng [đường học của cặp 2 triệu bước](../figures/bao-cao/chuyen-giao-2m.png) để chỉ ra khoảng cách xuất hiện ở đầu quá trình.*

## 8. Màn 1-4: năm lần thua ngay trước rìu · Chi · 1:00

- Bản cơ sở thắng 94/100. **5 trong 6 lượt thua** kết thúc ở x = 2.231–2.233, ngay gần rìu. Một số checkpoint sớm còn đứng kẹt hơn 1.450 bước.
- Khi train, Chi thưởng +10 lúc chạm đích, thưởng khi vượt vị trí xa nhất từng đạt, phạt đứng yên sau 30 bước và cắt lượt sau 150 bước không tiến.
- Bản Chi 3 triệu bước thắng **100/100** khi tắt shaping, mỗi lượt kết thúc sau 189–190 bước. Bản Linh cũng thắng 100/100 nhưng cần 9,5 triệu bước; nhóm chọn bản Chi vì tốn ít bước hơn.

*Chiếu đoạn cuối [video 1-4](../nop-bai/danh-gia/1-4.mp4). Baseline và bản Chi khác cả seed lẫn ngân sách, nên chưa thể quy toàn bộ cải thiện cho shaping.*

## 9. Màn 4-2: Mario đi xa hơn cả cột cờ và vẫn thua · Chi · 0:55

| Kết thúc của checkpoint 1 triệu bước | Vị trí x | Số lượt trên 100 |
|---|---:|---:|
| Chạm cờ | 3.161 | 6 |
| Đi vào warp zone rồi hết giờ | 3.518–3.569 | 56 |

Một nhánh phụ đưa Mario đến tọa độ lớn hơn đích. Thưởng theo quãng đường có thể khuyến khích rẽ sai đường. **Đếm lượt chạm cờ mới phát hiện được vấn đề mà x trung bình che khuất.**

*Chiếu [phân bố vị trí cuối lượt](../figures/bao-cao/vi-tri-ket-thuc.png), chỉ vào cụm bên phải cờ. Hướng kiểm chứng tiếp theo là tắt thưởng tiến độ và giữ nguyên seed, nguồn trọng số, ngân sách.*

## 10. Vì sao đầu tư thêm vào 2-4? · Hiền · 1:00

- Ở mốc 1 triệu bước, Hiền chấm được **18/20** ở 2-4, so với 4/20 ở 7-1, 1/20 ở 4-2 và 0/20 ở 8-1. Nhóm chọn 2-4 cho phần ngoài danh sách.
- Dùng trọng số 1-4 của Chi, khởi tạo lại optimizer, dùng phần thưởng cơ sở. Khi tiếp tục trên chính màn 2-4, giữ optimizer và kéo lịch train từ 1 lên 3 triệu bước.

| Checkpoint 2-4 | 1 triệu | 2 triệu | 2,5 triệu | 3 triệu |
|---|---:|---:|---:|---:|
| Chấm 20 lượt | 18 | 17 | 18 | **20** |
| Chấm 100 lượt | 88 | — | — | **98** |

*Trên [đường học 2-4](../figures/bao-cao/2-4-duong-cong.png), KL tăng ở mốc 1 triệu khi tốc độ học tăng trở lại. Sau một lần ngắt, 73.728 bước được chạy lại. Mức tăng 88 → 98 gắn với cả ngân sách lẫn lịch học.*

## 11. Kết quả cuối và demo màn ngoài danh sách · Hiền · 1:05

| Màn | Mô hình được chọn | Bài chấm 20 lượt | Kiểm tra 100 lượt |
|---|---|---:|---:|
| 1-1 | Cúc · học từ đầu | 20/20 | 100/100 |
| 1-4 | Chi · chuyển giao và shaping | 20/20 | 100/100 |
| 2-4 | Hiền · chuyển giao và train tiếp | 20/20 | 98/100 |

**Cả ba vượt ngưỡng 80% theo đề.** Với số liệu nhóm đo, công thức cho 25/25 ở 1-1, 15/15 ở 1-4 và +10 cho 2-4.

*Chiếu 20–25 giây cuối [video đánh giá 2-4](../nop-bai/danh-gia/2-4.mp4). Video minh họa một lượt; bảng tổng hợp tất cả các lượt. Có thể đối chiếu [JSON đánh giá và các video](../nop-bai/danh-gia/) với [danh mục checkpoint](../nop-bai/model_manifest.json).*

## 12. Điều nhóm rút ra · Cúc · 0:45

1. Chuyển giao giúp Mario đi sâu sớm hơn ở 1-4. Trên 2-4, muốn đo riêng lợi ích đó, cần thêm một bản học từ đầu cùng ngân sách.
2. Phần thưởng phải khớp đường tới đích. Hành vi vào warp zone ở 4-2 cho thấy vì sao cần xem cả vị trí kết thúc lẫn video.
3. Lưu checkpoint, cấu hình, lịch resume và kết quả từng lượt giúp nhóm giải thích được cả lần thắng lẫn lần thua.

**Đóng góp:** Hiền phụ trách wrapper, train/eval và 2-4. Linh viết mạng, so sánh γ và vẽ đường học. Cúc viết GAE, value loss và chạy đối chứng chuyển giao. Chi viết cập nhật PPO, shaping và phân tích thất bại.

*Kết thúc ở phút 10, dành 5 phút tiếp theo cho hỏi đáp.*
