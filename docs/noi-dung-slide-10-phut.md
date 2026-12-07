# Nội dung slide trình bày 10 phút (bản nội dung, chưa dựng slide)

Mỗi trang nên có một thông điệp và tối đa một hình/bảng chính. Thời lượng dưới đây cộng đúng 10 phút. Các số liệu là trạng thái đã có trong repo sau commit `eaa154a`; trước khi xuất slide cuối cần đối chiếu lại checkpoint nộp và video với Hiền.

| Slide | Người nói | Thời gian | Thông điệp đặt trên slide | Hình/số liệu chính | Ý nói ngắn |
|---|---|---:|---|---|---|
| 1. Bài toán và mục tiêu | Hiền | 0:45 | Dùng PPO điều khiển Mario từ ảnh để vượt 1-1, 1-4 và thử màn ngoài danh sách | Sơ đồ 1-1 → 1-4 → 2-4; ngưỡng 16/20 | Nêu 1-1 là nền, 1-4 là màn thưởng, 2-4 là thử thách ngoài danh sách. |
| 2. Môi trường và thiết lập | Hiền | 1:15 | 4 ảnh xám 84×84, 7 hành động; 16 môi trường × 256 bước | Chuỗi tiền xử lý và bảng thông số 16 env, 2 Torch threads, 4096 mẫu/rollout | Frame skip 4, reward scalar hóa, CPU; checkpoint thực tế 3.002.368 bước cho ngân sách 3M. Nguồn: [`bao-cao-phan-hien.md`](bao-cao-phan-hien.md). |
| 3. PPO học như thế nào | Linh | 1:15 | Actor chọn hành động, critic ước lượng giá trị; PPO cắt bước thay đổi chính sách | Sơ đồ ActorCritic; công thức tỷ số xác suất và vùng clip 1±0,2 | GAE tính advantage; entropy giúp khám phá; approx KL và clipfrac là chẩn đoán, không phải điểm chơi. |
| 4. Đường cong học 1-1 | Linh | 1:15 | Cả bốn lượt đều tăng x/lợi tức và gần chạm trần vào cuối 3M | Chọn 4 ô lợi tức, x, flag rate, entropy từ [`so-sanh-gamma-1-1.png`](../figures/so-sanh-gamma-1-1.png) | γ=0,9 tăng nhanh hơn lúc đầu; cuối cùng cả bốn đều tốt. Log train là xu hướng, không thay đánh giá độc lập. |
| 5. So sánh γ | Linh | 1:00 | γ=0,99 nhỉnh hơn 1/20 mỗi seed ở chấm 20 lượt; chưa chứng minh ưu thế tổng quát | Bảng 0,9: 19/20, 19/20; 0,99: 20/20, 20/20; 2 seed, cùng 3M | Nhấn mạnh tất cả dùng 16 env, 256 steps; Cúc 100/100 và Chi 98/100 trên 100 lượt bổ sung nhưng thiếu 100 lượt của nhóm γ=0,9. Nguồn: [`thi-nghiem-gamma.md`](thi-nghiem-gamma.md). |
| 6. Màn thưởng 1-4 và chuyển giao | Cúc | 1:30 | Chuyển giao giúp x tăng sớm hơn, nhưng kết quả cuối 1M tương đương train từ đầu | Đồ thị [`so-sanh-chuyen-giao-tu-dau-1-4.png`](../figures/so-sanh-chuyen-giao-tu-dau-1-4.png); 100 lượt: 94/100 so với 91/100 | Cùng γ=0,99, seed 1, ngân sách 1M; x≥2000 ở 143k so với 238k. Bản 1-4 nhóm chọn về sau là Chi 3M, 100/100 (Linh cũng 100/100 nhưng dùng nhiều bước hơn). Nguồn: [`ket-luan-cuc-1-4-chuyen-giao-vs-tu-dau.md`](ket-luan-cuc-1-4-chuyen-giao-vs-tu-dau.md), [`best_models/1-4/selected-20261204/model_info.json`](../best_models/1-4/selected-20261204/model_info.json). |
| 7. Thất bại, shaping và demo | Chi | 1:15 | Phân tích vị trí chết dẫn đến shaping có mục tiêu trên 1-4 | [`chi-x-cuoi-1-4-truoc-sau-shaping.png`](../figures/chi-x-cuoi-1-4-truoc-sau-shaping.png); video 1-4 | Trước shaping nhiều lỗi sát Bowser/rìu; sau shaping bản Chi đạt 20/20, 100/100. Shaping chỉ bật khi train; chấm trong môi trường chuẩn. Nguồn: [`chi-phan-tich-that-bai-va-ppo.md`](chi-phan-tich-that-bai-va-ppo.md). |
| 8. Kết quả cuối và giới hạn | Hiền | 1:00 | 1-1 và 1-4 đã vượt ngưỡng; 2-4 đạt 98/100 ở 3M | Bảng: 1-1 20/20, 100/100; 1-4 20/20, 100/100; 2-4 20/20, 98/100 | 2-4 ở 1M là 18/20, 88/100; train tiếp lên 3M cải thiện lên 20/20, 98/100. Chỉ nói 2-4 có điểm thưởng nếu quy định của thầy chấp nhận màn này. Nguồn: `best_models/{1-1,1-4/selected-20261204,2-4}/model_info.json`. |
| 9. Chốt và chuyển hỏi đáp | Cả nhóm | 0:45 | PPO đạt kết quả tốt ở ba màn được đo, nhưng số seed còn ít | Một khung tổng kết + phân công hỏi đáp | Nói giới hạn: γ chỉ hai seed, shaping/chuyển giao chỉ một seed; không biến khác biệt nhỏ thành kết luận chắc chắn. |

## Câu hỏi dự phòng cho cả nhóm (không cần thêm slide)

- **PPO clip làm gì?** Chặn lợi ích từ tỷ số xác suất vượt vùng 1±ε để mỗi lần cập nhật không đổi chính sách quá mạnh; đây không phải cơ chế bảo đảm hiệu năng tăng đều.
- **GAE và terminated/truncated?** GAE cộng phần dư TD có chiết khấu; `terminated` là kết thúc thực nên không bootstrap giá trị trạng thái sau, còn `truncated` do giới hạn thời gian/bước vẫn cần bootstrap ở quan sát cuối.
- **Entropy, KL, clipfrac khác nhau?** Entropy đo mức ngẫu nhiên của chính sách; approx KL xấp xỉ độ đổi giữa chính sách mới và cũ; clipfrac là phần mẫu có tỷ số xác suất nằm ngoài vùng clip. Diễn giải cả ba cùng tỷ lệ thắng.
- **Tại sao 3.002.368 thay vì đúng 3M?** Thu 16×256=4096 bước mỗi rollout nên vòng huấn luyện dừng ở mốc rollout đầu tiên vượt 3M.
- **Tại sao không khẳng định γ=0,99 tốt hơn?** Mỗi seed chỉ hơn 1/20, cùng một seed đánh giá; cần thêm seed/episode cân bằng giữa hai γ.

## Chỗ cần nhóm xác nhận trước khi dựng slide

- Hiền xác nhận checkpoint cuối, JSON và video nộp, cũng như quy định thầy có tính 2-4 là màn ngoài danh sách hay không.
- Cúc, Chi gửi phiên bản hình và câu nói chốt cuối; nếu kết quả của họ đổi, cập nhật slide 6–7, không giữ số cũ.
- Chốt ai nói slide 9 và bấm giờ thật để tổng thời lượng không vượt 10 phút.
