| Nhánh | train 11 | train 22 | train 33 | Gộp | Khoảng Wilson của lượt chơi | Tổng bước TB |
|---|---:|---:|---:|---:|---:|---:|
| ppo_original | 0/60 | 0/60 | 0/60 | 0/180 | 0%–2% | 8,192 |
| fixed_high_0.03 | 0/60 | 0/60 | 0/60 | 0/180 | 0%–2% | 8,192 |
| fixed_mean_train | 0/60 | 0/60 | 0/60 | 0/180 | 0%–2% | 8,192 |
| shuffled | 0/60 | 0/60 | 0/60 | 0/180 | 0%–2% | 8,192 |
| learned_beta | 0/60 | 0/60 | 0/60 | 0/180 | 0%–2% | 8,192 |

| Chênh lệch số cờ, cùng seed train | 11 | 22 | 33 | Số cặp | Chênh dương |
|---|---:|---:|---:|---:|---:|
| learned_beta trừ ppo_original | +0 | +0 | +0 | 3 | 0/3 |
| learned_beta trừ shuffled | +0 | +0 | +0 | 3 | 0/3 |
| learned_beta trừ fixed_mean_train | +0 | +0 | +0 | 3 | 0/3 |

Khoảng Wilson chỉ phản ánh số lượt chơi, chưa gồm biến động giữa các seed train. Kết luận dựa vào bảng chênh lệch.
