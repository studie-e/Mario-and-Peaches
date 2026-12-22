# Chi · PPO thích ứng trên màn 4-2

Kaggle đã hoàn thành 15 lượt train. Mỗi phương án bắt đầu từ cùng mô hình 1-4 với Adam mới, dùng 8.192 bước cho từng seed train 11, 22, 33. Mỗi checkpoint cuối được chấm 20 lượt trên mỗi seed validation 8201, 8202, 8203.

| Phương án | Cờ seed train 11 | Cờ seed train 22 | Cờ seed train 33 | Tổng | x cuối trung bình | Bước validation gồm NOOP |
|---|---:|---:|---:|---:|---:|---:|
| PPO gốc, β = 0,01 | 0/60 | 0/60 | 0/60 | **0/180** | 298,8 | 9.650 |
| β cố định 0,03 | 0/60 | 0/60 | 0/60 | **0/180** | 287,2 | 9.766 |
| β cố định theo trung bình tập train | 0/60 | 0/60 | 0/60 | **0/180** | 283,8 | 9.628 |
| Xáo β trong rollout | 0/60 | 0/60 | 0/60 | **0/180** | 285,3 | 10.502 |
| β(s) từ predictor đã khóa | 0/60 | 0/60 | 0/60 | **0/180** | 280,2 | 9.284 |

Mỗi cấu hình được **0/180** cờ trên 9 ô (3 seed train × 3 seed chấm × 20 lượt). Đây là tổng số lượt, không phải 180 bản lặp độc lập: đơn vị lặp là seed train, và mỗi seed train chỉ có 60 lượt.

Trên tiêu chí chính, chênh lệch giữa β(s) và từng đối chứng bằng 0 ở cả ba seed train. Tại ngân sách này, tất cả phương án đều ở mức sàn của tỷ lệ lấy cờ. Số liệu x mô tả quãng đường, chưa đủ để chọn phương án thắng. Kết quả chỉ áp dụng cho lần chuyển giao và ngân sách đã thử.

Chi phí là 122.880 bước train và 48.830 bước validation. Kernel ghi nhận 2.754 giây cho vòng train và validation. Có 900 lượt đánh giá trên 15 lần train. Bộ chấm lưu x cuối, bước đi và NOOP từng lượt, còn số cờ nằm ở cấp nhóm 20 lượt.

**Vòng tiếp.** Cả năm cấu hình đều ở sàn 0/180 nên vòng này không phân biệt được phương án. Điểm xuất phát C11 ở bước 503.808 đã được chấm trên cùng ba seed validation: **15/60 (25%)** — 3/20, 7/20 và 5/20 — mỗi seed đều có lượt thắng lẫn thua ([chi tiết](c11-start-validation/README.md)). Vì vậy vòng tiếp nên khởi tạo từ C11 và so β = 0,01, β(s) và β xáo với cùng seed train, thay vì dùng mốc 1-4 đang ở sàn.

[Bảng kết quả và mã băm 15 checkpoint](official-results.json) · [45 log đánh giá](evaluation) · [Giao thức đã chạy](official-protocol.json) · [Kernel nguồn](https://www.kaggle.com/code/hiennguyen396/chi-official-r3-20261222).

Cúc đã chấm độc lập 15 checkpoint cuối và kaggle-run.json tương ứng theo [giao thức holdout](../../ppo-validation/round3_holdout.json) trên seed 9001–9003: cả năm nhánh đều **0/180**, mọi chênh lệch `learned_beta` trừ đối chứng bằng 0 ở 3/3 seed train. Xem [RESULTS.md](../../ppo-validation/round3-holdout/RESULTS.md). Hai bộ seed 8201–8203 và 9001–9003 cùng cho 0 cờ.
