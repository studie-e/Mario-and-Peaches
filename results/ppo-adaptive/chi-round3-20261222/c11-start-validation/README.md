# Kiểm tra điểm xuất phát C11 cho lần so sánh tiếp theo

Sau khi cả năm nhánh vòng 3 đạt 0/180, Hiền chạy thêm một phép đo để kiểm tra khả năng phân biệt kết quả ở màn 4-2. Dùng checkpoint C11 tại bước 503.808, SHA-256 `d309de4e96abd1571d1db516cff1a1b58c1a04476bf9abc8d343078a70ca4ab1`. Chấm trực tiếp bằng mario_ppo.evaluate với tối đa 3.000 bước mỗi lượt và 2 luồng CPU.

| Seed validation | Lấy cờ | Tỷ lệ | Bước kể cả NOOP |
|---|---:|---:|---:|
| 8201 | 3/20 | 15% | 8.150 |
| 8202 | 7/20 | 35% | 8.126 |
| 8203 | 5/20 | 25% | 8.165 |
| Tổng | 15/60 | 25% | 24.441 |

Mỗi seed đều có lượt thắng lẫn thua. C11 đã học 4-2 trước phép đo này. Tỷ lệ 25% mô tả điểm xuất phát, chưa đo tác động của β(s). Các seed trên đã được xem trong quá trình thiết kế.

## Đề xuất đối chứng tiếp theo

Khởi tạo cả ba nhánh từ cùng C11 và trạng thái Adam. So β = 0,01, β(s) từ MLP đã khóa Wave 1 và β xáo một lần trên mỗi rollout. Dùng cùng ba seed train 11, 22, 33 và 8.192 bước mới mỗi lần, dừng ở 512.000. Kế thừa cấu hình pilot C11 gồm 4 môi trường, 256 bước, 4 epoch, 8 minibatch, lr cố định 0,00001. Tổng 73.728 bước bổ sung. Cần chỉnh runner vòng 3 vì runner đó kiểm tra điểm bắt đầu 0 và điểm kết thúc 8.192.

Chốt trước bộ seed đánh giá độc lập với Cúc. Tính chênh lệch tỷ lệ cờ của β(s) với từng đối chứng theo từng seed train. Công bố tất cả các seed. Phép so này đo khả năng tiếp tục học trên 4-2, khác với câu hỏi chuyển từ 1-4 của vòng 3.

[Phiên Kaggle kiểm tra C11](https://www.kaggle.com/code/hiennguyen396/chi-c11-start-validation-20261222)
