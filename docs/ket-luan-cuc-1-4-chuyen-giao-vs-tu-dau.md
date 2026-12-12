# Màn thưởng 1-4: học chuyển giao so với huấn luyện từ đầu (Cúc, 03/12/2026)

> **Đã thay bằng [bao-cao-phan-cuc.md](bao-cao-phan-cuc.md) (07/12/2026).** Bản mới bổ sung cặp cùng ngân sách 2M (chuyển giao 97/100, từ đầu 98/100), kết quả màn thưởng 1-4 và màn ngoài danh sách 2-4. Phần dưới đây giữ lại làm lịch sử.

## Hai lần chạy được so sánh

Hai lần chạy dùng cùng cấu hình: γ = 0,99, seed 1, 16 môi trường × 256 bước, `total_steps` = 1M, `anneal_lr: true` và các khóa còn lại để mặc định. Chỉ khác nhau ở điểm xuất phát:

| Lần chạy | Điểm xuất phát | Thư mục |
|---|---|---|
| Chuyển giao (Hiền) | `best_models/1-1/xuat-phat-1-1.pt` (trọng số 1-1, bước = 0, optimizer mới) | `runs/1-4/hien-best-cuc-gamma099-seed1-1m-20261126` |
| Từ đầu (Cúc) | khởi tạo ngẫu nhiên (`resume: null`) | `runs/1-4/cuc-tu-dau-g099-seed1-1m` |

## Kết quả chấm theo lệnh Mục 4 (`--seed 2026`, tối đa 3000 bước)

| Lần chạy | Checkpoint | 20 lượt | 100 lượt | x trung bình (100 lượt) |
|---|---|---|---|---|
| Chuyển giao | 1M | 0,85 | **0,94** | 2254 |
| Từ đầu | 0,5M | 0,90 | – | – |
| Từ đầu | 1M | **0,95** | **0,91** | 2235 |

Cả hai đều vượt ngưỡng 0,8. Với 100 lượt, hai tỉ lệ 0,94 và 0,91 chênh nhau 3 điểm phần trăm, trong khi khoảng tin cậy 95% của mỗi tỉ lệ rộng khoảng ±5–6 điểm, nên hai checkpoint cuối **không khác nhau rõ ràng**. Ở mức 20 lượt, thứ tự còn bị đảo ngược (0,85 so với 0,95), cho thấy 20 lượt chưa đủ để phân biệt hai lần chạy.

JSON: `danh-gia-tam/1-4_cuc-tu-dau-g099-seed1-1m_step_*.json`, `results/so-sanh-chuyen-giao-tu-dau-1-4/tu-dau_step_001003520_100.json`.

## Tốc độ học (`progress.csv`, trung bình 100 lượt gần nhất)

| Mốc | Chuyển giao | Từ đầu |
|---|---|---|
| x trung bình ≥ 2000 | 143k bước | 238k bước |
| flag_rate ≥ 0,5 | 299k bước | 295k bước |
| flag_rate ≥ 0,8 | 508k bước | 528k bước |

Hình: `figures/so-sanh-chuyen-giao-tu-dau-1-4.png`.

## Nhận xét

- Học chuyển giao **khởi động nhanh hơn rõ rệt**: lần chạy chuyển giao đạt x ≈ 2000 sớm hơn khoảng 95k bước, vì trọng số từ 1-1 đã biết chạy sang phải và nhảy qua chướng ngại. Entropy ban đầu thấp (≈ 0,4 rồi tăng lên ≈ 0,8), trong khi lần chạy từ đầu bắt đầu ở ≈ 1,95 (gần ln 7, tức chính sách gần như đều). Approx KL và clipfrac của lần chạy chuyển giao cao ở vài lần cập nhật đầu, vì chính sách 1-1 phải điều chỉnh cho màn mới.
- Lợi thế đó **không kéo dài đến lúc chạm cờ**: hai đường flag_rate gần như trùng nhau từ khoảng 150k bước, và cả hai cùng qua 0,8 quanh mốc 0,5M. Đoạn khó của 1-4 (cuối lâu đài) phải học lại ở cả hai lần chạy, nên kinh nghiệm từ 1-1 giúp ít.
- Kết luận: trên 1-4, học chuyển giao giúp đi nhanh hơn ở giai đoạn đầu nhưng không làm tăng kết quả cuối. Đây mới là **một seed mỗi bên**, nên chưa đủ để kết luận chắc chắn.

## Về ngân sách 10M

Lần chạy từ đầu không chạy tiếp lên 10M, vì:
1. Lần chạy đã đạt ≥16/20 ở 1M, nên mục tiêu C không cần thêm bước.
2. So sánh chỉ hợp lệ khi hai bên có cùng `total_steps` (mục 0.1). Hai lần chạy hiện cùng là 1M.
3. Nếu `resume` checkpoint 1M với `total_steps=10M`, lr sẽ bật từ 0 lên 0,9·lr (lịch anneal tính lại theo tổng mới). Đường cong khi đó không giống một lần chạy 10M thật.

Nên dùng thời gian máy còn lại cho màn ngoài danh sách (+10).
