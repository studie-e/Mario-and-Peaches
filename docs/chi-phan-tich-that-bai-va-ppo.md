# Phần báo cáo của Chi: Hàm mất mát PPO, Tổng hợp kết quả và Phân tích thất bại

Tài liệu này tổng hợp đầy đủ các phần việc của **Chi** theo phân công trong `ke-hoach-mario-ppo.md` (từ Buổi 2 đến hết Tuần 5 / Buổi 6), giữ nguyên toàn bộ kết quả và mã nguồn đã hoàn thành trước đó. Bản cập nhật ngày 10/12/2026 bổ sung kết quả chấm chính thức màn thưởng `1-4` và kết quả chưa đạt của màn ngoài danh sách `4-2` (nguyên nhân: progress bonus bị warp zone "hack").

---

## 1. Mô tả hàm mất mát PPO và vòng cập nhật (cho Mục 1 "Cài đặt" của báo cáo)

Trong `mario_ppo/ppo.py`, Chi phụ trách 3 hàm cốt lõi của bước cập nhật PPO:

1. **Mục tiêu cắt chính sách (`clipped_policy_loss`):**
   Với tỉ số xác suất $r_t(\theta) = \exp(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t))$ và ước lượng lợi thế $\hat{A}_t$, hàm mất mát chính sách được tối thiểu hóa là:
   $$L^{\text{CLIP}}(\theta) = -\frac{1}{|\mathcal{B}|} \sum_{t \in \mathcal{B}} \min\!\left(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)$$
   - Khi $\hat{A}_t > 0$ (hành động tốt hơn trung bình), tỉ số $r_t$ bị chặn trên ở $1 + \epsilon$ ($\epsilon = 0{,}2$) để không tăng xác suất quá đột ngột.
   - Khi $\hat{A}_t < 0$ (hành động kém hơn trung bình), tỉ số $r_t$ bị chặn dưới ở $1 - \epsilon$ để tránh đẩy xác suất hành động đó về 0 quá nhanh.

2. **Hàm mất mát tổng (`ppo_loss`):**
   $$L(\theta) = L^{\text{CLIP}}(\theta) + c_v L^{\text{VF}}(\theta) - c_e \mathcal{H}(\pi_\theta(\cdot \mid s_t))$$
   - Khi `norm_adv: true`, lợi thế được chuẩn hóa trên từng mini-batch theo $\hat{A}' = (\hat{A} - \mu_{\hat{A}}) / (\sigma_{\hat{A}} + 10^{-8})$ với `std(unbiased=False)`, chỉ đưa vào nhánh actor; mục tiêu `returns` của critic được giữ nguyên để tránh làm méo thang giá trị.
   - Trong cấu hình nhóm (`configs/default.yaml`): `clip_coef = 0.2`, `vf_coef = 0.25`, `ent_coef = 0.01`, `clip_vloss = false`.
   - Đồng thời tính `approx_kl` và `clipfrac` dưới khối `torch.no_grad()` để chẩn đoán mức độ dịch chuyển chính sách sau cập nhật.

3. **Vòng cập nhật nhiều epoch (`ppo_update`):**
   - Mỗi lần cập nhật nhận đoạn thu kích thước $B = T \times N = 256 \times 16 = 4096$ mẫu.
   - Lặp `update_epochs = 4` epoch; mỗi epoch xáo trộn ngẫu nhiên bằng `torch.randperm(B)` rồi chia thành `num_minibatches = 8` mini-batch (512 mẫu/mini-batch).
   - Mỗi mini-batch tính gradient, cắt chuẩn gradient bằng `clip_grad_norm_(..., max_grad_norm=0.5)` và cập nhật Adam (`anneal_lr: true` giảm tuyến tính từ `2.5e-4` về `0`).
   - Hỗ trợ dừng sớm theo epoch nếu `target_kl` được đặt và `approx_kl` trung bình của epoch vượt ngưỡng.

---

## 2. Tổng hợp các lần chạy đã hoàn thành của Chi (để chép vào bảng theo dõi chung)

> Ghi chú: `docs/bang-theo-doi.csv` gốc được giữ nguyên không sửa; bảng dưới đây là số liệu đã xác minh từ `runs/chi/`, `runs/5-2/`, `runs/6-1/` và `results/`.

| Màn | Thư mục chạy | Cấu hình chính | Số bước | Tốc độ (sps) | `flag_rate` (20 lượt, seed 2026) | `flag_rate` (100 lượt, seed 2026) | `mean_x_pos` | Ghi chú từ log & đánh giá |
|---|---|---|---:|---:|---:|---:|---:|---|
| `1-1` | `runs/chi/` | Từ đầu, `gamma=0.99`, `seed=2` | 3.002.368 | 90,4 | **1,00** (20/20) | **0,98** (98/100) | 3161,0 (20L) / 3145,4 (100L) | Hội tụ ổn định, 2 lượt hụt ở 100L tại `x=2009` và `2752` |
| `1-4` | `runs/1-4/chi/` | Chuyển giao từ `xuat-phat-1-1.pt`, `gamma=0.99`, `seed=2`, `CastleRewardShaping` | 3.002.368 | 139,5 | **1,00** (20/20) | **1,00** (100/100) | 2253,8 (20L) / 2252,9 (100L) | Không còn lượt chết ở cụm Bowser/rìu; mọi lượt kết thúc ở `x≈2244–2256` sau `189–190` bước |
| `4-2` | `runs/4-2/chi/` | Chuyển giao 1-4 shaping, `seed=3`, tiếp tục shaping | 3.325.952 (run; chấm checkpoint 1M) | 100,8 | **0,00** (0/20) | **0,06** (6/100) | 2819,7 (20L) / 3035,8 (100L) | 56/100 lượt đi vào warp zone `x≈3518–3569` thay vì chạm cờ `x≈3161`; phân tích ở Mục 5 |
| `5-2` | `runs/5-2/` | Chuyển giao từ `xuat-phat-1-1.pt`, `gamma=0.99`, `seed=1` | 1.003.520 | 81,2 | — | **0,00** (0/100) | 1595,5 | Train cuối có 0,01 trên 100L gần nhất nhưng đánh giá 100L đạt 0/100; chết dày ở đầu màn (`x ≈ 710–748`) |
| `6-1` | `runs/6-1/` | Chuyển giao từ `xuat-phat-1-1.pt`, `gamma=0.99`, `seed=1` | 1.003.520 | 85,1 | — | **0,88** (88/100) | 2908,7 | Chuyển giao tốt sau 1M bước, 12 lượt thất bại rải trong `x = 1633–2809` |

Biểu đồ đường cong học so sánh `5-2` và `6-1` (tạo bằng `scripts/ve_do_thi.py`): `figures/chi-duong-cong-5-2-6-1.png`.
Nhận xét nhanh: ở bước đầu tiên (`4096`) của cả hai lần chuyển giao `5-2` và `6-1`, `approx_kl` vọt lên khoảng `0,05` và `clipfrac` khoảng `0,24` trước khi giảm nhanh về `< 0,015`. Nguyên nhân là actor kế thừa từ 1-1 đã có chính sách khá dứt khoát (entropy ban đầu chỉ `0,59–0,79` thay vì `~1,94` như khi học từ đầu), trong khi critic và Adam mới khởi tạo trên màn mới tạo lợi thế lớn ở các batch đầu.

---

## 3. Phân tích thất bại (cho Mục 5 của báo cáo)

Tất cả biểu đồ vị trí `x_pos` cuối lượt dưới đây được tạo bằng `scripts/failure_analysis.py` từ các tệp JSON đánh giá theo giao thức Mục 4 (`seed=2026`, `max_steps=3000`).

### 3.1 Màn 1-1 (`figures/chi-x-cuoi-1-1.png`)
- **Lần chạy của Chi (`results/so-sanh-1-1-100-luot/chi.json`, 100 lượt):** `98/100` chạm cờ (`x = 3161`), `mean_x_pos = 3145,39`. Chỉ có 2 lượt thất bại ở `x = 2009` (`181` bước) và `x = 2752` (`242` bước) — tương ứng vùng hố nhảy/bậc thang nửa sau màn khi chuỗi NOOP khởi đầu làm lệch nhịp nhảy.
- **Bản nộp 1-1 (`nop-bai/danh-gia/ket-qua-1-1.json`, 20 lượt):** `19/20` chạm cờ, 1 lượt thất bại tại `x = 2467` (`267` bước).

### 3.2 Thăm dò màn thưởng của Chi: 5-2 và 6-1 (`figures/chi-x-cuoi-5-2-6-1.png`)
- **Màn 5-2 (`0/100` thắng, `mean_x_pos = 1595,5`, `min_x = 710`, `max_x = 2778`):**
  - Phân bố thất bại chia thành nhiều cụm rõ rệt thay vì chạm đích: **28/100 lượt** dừng trong khoảng `x = 710–748` (ngay cụm hố nhảy và kẻ địch đầu màn), thêm **13/100 lượt** ở `x = 1076–1089`, phần còn lại rải đều đến `2778`.
  - Thời lượng mỗi lượt ngắn (`≤ 282` bước), không có lượt kẹt hết giờ: Mario chết chủ động do chưa học được nhịp nhảy qua các hố rộng và đạn búa/bọ ở 5-2 trong ngân sách 1M bước. Điều này giải thích vì sao 5-2 bị loại khi chọn màn thưởng.
- **Màn 6-1 (`88/100` thắng, `mean_x_pos = 2908,7`, `min_x = 1633`, `max_x = 2969`):**
  - Dù đã vượt ngưỡng `0,80` (`88/100`), 12 lượt thất bại tập trung ở nửa sau màn (`x = 1633`, `2039–2186`, `2380`, `2673–2809`) trước cột cờ `x = 2969`, nơi Lakitu thả Spiny và các bậc nhảy cao khiến một số chuỗi NOOP khởi đầu dễ mất nhịp.

### 3.3 Màn thưởng nhóm đã chọn: 1-4 (`figures/chi-x-cuoi-1-4.png`)
Dữ liệu đánh giá hiện có trên màn 1-4 (từ các lần chạy của Hiền và Cúc) cho thấy **3 dạng thất bại đặc trưng**:

1. **Chết ở các đoạn bẫy dung nham / thanh lửa giữa màn (`x ≈ 234`, `1297–1299`, `1591`):**
   - `hien-tham-do-1m` mốc 500k (`16/20`): 1 lượt chết sớm tại `x = 234` (27 bước) và 1 lượt tại `x = 1297` (110 bước).
   - `hien-tham-do-1m` mốc 1M (`18/20`): cả 2 lượt thất bại đều rơi đúng tại `x = 1299` (110 bước).
   - `best_models/1-4/evaluation_100.json` (`94/100`): có 1 lượt chết tại `x = 1591` (140 bước).
2. **Chết ngay sát rìu / khu vực Bowser (`x ≈ 2159–2233`):**
   - `hien-best-cuc-gamma099-seed1-1m-20261126` mốc 500k (`16/20`, `mean_x_pos = 2255,55`): **cả 4/4 lượt thất bại** đều chết ở `x = 2226, 2231, 2231, 2232` (`193–194` bước), chỉ cách vị trí chạm rìu (`x ≈ 2258–2268`, `197–205` bước) khoảng ~30 pixel.
   - Ở mốc 1M của cùng lần chạy (`94/100` trên 100 lượt): **5/6 lượt thất bại** vẫn nằm trong dải hẹp `x = 2231–2233` (`193–195` bước).
   - `cuc-tu-dau-g099-seed1-1m` (`evals.csv` 5 lượt): lượt thất bại ở cả mốc 500k và 1M cũng rơi tại `x = 2160` và `x = 2159` (ngay trước phòng Bowser).
3. **Lưỡng lự / kẹt hết giờ ở cuối màn (`steps = 1454` và `1481` tại `x ≈ 2266–2270`):**
   - Ở `hien-tham-do-1m` mốc 500k, có 2 lượt đạt `x = 2266` và `2270` nhưng kéo dài tới `1454` và `1481` bước thay vì kết thúc ở `~193` bước: Mario đi tới sát rìu/vùng Bowser rồi chần chừ hoặc kẹt hành động mà không chạm rìu thành công.

**Kết quả sau khi áp dụng `CastleRewardShaping` (checkpoint 3M của Chi, chấm đúng Mục 4):**
- **20 lượt:** `flag_rate = 1,00` (20/20), `mean_x_pos = 2253,75`.
- **100 lượt:** `flag_rate = 1,00` (100/100), `mean_x_pos = 2252,86`.
- Không còn lượt chết ở các cụm `x ≈ 1297–1299`, `1591`, `2226–2233`; mọi lượt kết thúc ở `x ≈ 2244–2256` sau `189–190` bước, tức không còn trạng thái kẹt `>1400` bước.
- JSON: `runs/1-4/chi/evaluation_20.json`, `runs/1-4/chi/evaluation_100.json`; video demo: `runs/1-4/chi/1-4-demo.mp4`.
- Biểu đồ trước/sau: `figures/chi-x-cuoi-1-4-truoc-sau-shaping.png`; sau shaping: `figures/chi-x-cuoi-1-4-sau-shaping.png`.
- So với baseline `best_models/1-4` (17/20 = 0,85 và 94/100 = 0,94), shaping nâng lên 20/20 và 100/100. Đây là **một seed** cho mỗi bên, nên báo cáo ghi nhận là bằng chứng mạnh, không khẳng định chắc chắn cho mọi seed.

---

## 4. Mẹo định hình phần thưởng của Chi cho màn 1-4 (đã chạy Kaggle)

Từ 3 dạng thất bại trên, Chi đề xuất wrapper `CastleRewardShaping` (đặt ở cuối `mario_ppo/wrappers.py`, chỉ bật trong khối `if not eval_mode:` của `mario_ppo/env.py`, nên **không thay đổi môi trường đánh giá**):

| Thành phần shaping | Tham số cấu hình (`configs/chi_1-4_shaping.yaml`) | Mục tiêu xử lý thất bại |
|---|---|---|
| Thưởng chạm rìu / cờ | `env.shaping_flag_bonus: 10.0` | Tạo tín hiệu dương rõ rệt khi `flag_get=True` để thắng nỗi sợ phạt chết (`-1,67`) ngay trước Bowser ở `x ≈ 2226–2233` |
| Thưởng tiến độ kỷ lục | `env.shaping_progress_bonus: 0.01` | Thưởng `0,01` cho mỗi pixel vượt `best_x` mới (không thưởng khi đi lùi/lặp lại), củng cố vượt qua các bẫy `x ≈ 1297–1591` |
| Phạt đứng yên & cắt lượt kẹt | `env.shaping_stall_grace_steps: 30`, `env.shaping_stall_penalty: 0.05`, `env.max_no_progress_steps: 150` | Tránh tình trạng đứng lưỡng lự >1400 bước ở cuối màn; cắt lượt bằng `truncated=True` để GAE vẫn bootstrap `final_values` đúng |

### Notebook Kaggle của Chi
- **Tệp notebook:** `notebooks/kaggle_train_chi_1-4.ipynb`
- **Cấu hình:** `configs/chi_1-4_shaping.yaml` (`level=1-4`, `seed=2`, `resume=best_models/1-1/xuat-phat-1-1.pt`, `gamma=0.99`, `num_envs=16`, `num_steps=256`, `torch_threads=2`, `total_steps=3_000_000`).
- **Quy trình chạy trên Kaggle:**
  1. Push nhánh `cheese` lên GitHub.
  2. Tải `notebooks/kaggle_train_chi_1-4.ipynb` lên Kaggle (Accelerator = `None`, Internet = `On`).
  3. Bấm **Save & Run All (Commit)**. Notebook tự chạy `pytest`, huấn luyện 3M bước (hoặc resume nếu cần lên 5M–10M), chấm lại mọi checkpoint theo đúng lệnh Mục 4 (`20` lượt, `seed=2026`), ghi video tốt nhất, và sinh biểu đồ `failure_analysis.py` + `ve_do_thi.py`.

### Kết quả chạy Kaggle và so sánh trước/sau shaping trên 1-4
- Commit chạy Kaggle: `6354e09` (run `runs/1-4/chi/`, 3M bước; log/progress/evals đã có trong repo).
- Tốc độ thực tế: `139,5` sps | Tổng bước đạt được: `3.002.368`.
- `flag_rate` (20 lượt, `seed=2026`): **1,00** (20/20) | `mean_x_pos`: `2253,75`.
- `flag_rate` (100 lượt, `seed=2026`): **1,00** (100/100) | `mean_x_pos`: `2252,86`.
- So với baseline chuyển giao không shaping (`best_models/1-4/`: `0,85` ở 20 lượt, `0,94` ở 100 lượt): shaping nâng lên **20/20** và **100/100**; cụm chết `x = 2231–2233` và lỗi kẹt cuối màn không còn xuất hiện. Đây là một seed mỗi bên, nên kết luận trong báo cáo là "bằng chứng mạnh", không phải "chắc chắn cho mọi seed".

---

## 5. Màn ngoài danh sách 4-2 (kết quả Buổi 6)

`4-2` là màn underground (ống, hố, kẻ địch), **không thay thế** kết quả 1-4 và chỉ có thể lấy tối đa +10 điểm thưởng. Kết quả cuối cùng là **chưa đạt**: chỉ có **6/100** lượt chạm cờ ở lần chấm 100 lượt (0/20 ở lần chấm 20 lượt), dưới xa ngưỡng 16/20, nên nhóm không nộp 4-2 thay cho 1-4. Phần này được giữ lại vì nó cho thấy rất rõ một mặt trái của định hình phần thưởng: thưởng theo `x_pos` có thể bị "hack" bởi một khu vực bí mật có `x` lớn hơn vị trí cờ.

### 5.1 Thăm dò baseline trên 4-2

| Checkpoint nguồn | `flag_rate` (20 lượt) | `mean_x_pos` | Nơi chết |
|---|---:|---:|---|
| 1-1 (`best_models/1-1/xuat-phat-1-1.pt`) | 0/20 | 235,7 | `x ≈ 197–345`, sau `22–39` bước |
| 1-4 shaping của Chi (`runs/1-4/chi/checkpoint_3m.pt`) | 0/20 | 215,6 | `x ≈ 191–350`, sau `23–38` bước |

- Nút thắt đầu tiên là hố/ống ngay đầu màn (`x ≈ 200`), nên shaping cho 4-2 vẫn giữ ba thành phần: thưởng tiến độ theo `best_x`, phạt đứng yên/cắt lượt kẹt, và thưởng chạm cờ.
- JSON baseline: `results/chi-4-2-baseline-20261206/`.

### 5.2 Lần chạy chuyển giao + shaping

- **Notebook:** `notebooks/kaggle_train_chi_4-2.ipynb`
- **Cấu hình:** `configs/chi_4-2_shaping.yaml`
- **Nguồn chuyển giao:** `runs/1-4/chi/checkpoint_3m.pt` (1-4 shaping, 100/100); notebook tạo checkpoint chuyển giao bằng `scripts/chuyen_giao.py`.
- **Seed:** `3` (khác seed 2 của 1-4).
- **Ngân sách dự kiến:** `5.000.000` bước, `num_envs=16`, `num_steps=256`, `gamma=0.99`, `torch_threads=2`; notebook đặt `TIME_LIMIT=10.5h`.
- **Thực tế:** dừng ở `3.325.952` bước sau khoảng `10,5` giờ, tốc độ `100,8` sps. Repo chỉ còn `checkpoint_1m.pt` (`1.003.520` bước); các checkpoint sau 1M không được đưa về repo, nên **mọi con số chấm chính thức dưới đây là của checkpoint 1M**, còn diễn biến 1M → 3,33M chỉ đọc từ `progress.csv`.
- **Định hình phần thưởng:** giống 1-4 (`flag_bonus=10.0`, `progress_bonus=0.01`, `stall_grace_steps=30`, `stall_penalty=0.05`, `max_no_progress_steps=150`).

Diễn biến trong lúc train (`runs/4-2/chi/progress.csv`):

| Mốc bước | `x_pos` trung bình | `flag_rate` train | Ghi chú |
|---:|---:|---:|---|
| 500k | 2.176,6 | 0,01 | Bắt đầu vượt hố đầu màn |
| 782k | 2.715,0 | **0,16** | Đỉnh `flag_rate` trong toàn bộ lần chạy |
| 1,0M | ≈ 2.960–3.050 | 0,03–0,08 | Checkpoint còn lại trong repo |
| 1,25M | 3.133,4 | 0,11 | Đã tiến gần vùng cờ (`x ≈ 3161`) |
| 1,5M | 3.076,6 | 0,01 | Bắt đầu giảm |
| 1,75M | 3.276,4 | 0,00 | Vượt qua vùng cờ, không còn chạm cờ |
| 2,0M | 3.447,2 | 0,00 | Tiến sát vùng warp zone |
| 3,33M | 3.520,1 | 0,00 | Dừng do giới hạn thời gian |

Điểm đáng chú ý: `flag_rate` train đạt đỉnh `0,16` ở 782k rồi **giảm dần về 0** trong khi `x_pos` vẫn tăng. Đây không phải dao động ngẫu nhiên đơn thuần; nó khớp với việc chính sách chuyển sang một đường đi có `x` cao hơn nhưng không chạm cờ.

### 5.3 Kết quả chấm chính thức checkpoint 1M

- **20 lượt, `seed=2026`:** `flag_rate = 0,00` (0/20), `mean_x_pos = 2819,65`.
- **100 lượt, `seed=2026`:** `flag_rate = 0,06` (6/100), `mean_x_pos = 3035,83`.
- Trong 100 lượt: **56 lượt** kết thúc ở `x ≈ 3518–3569` sau `1976–2005` bước — đi vào màn hình **“WELCOME TO WARP ZONE!”** rồi hết giờ (đồng hồ về `TIME 000`), không phải chết ở hố; **6 lượt** chạm cờ ở `x = 3161` sau `384–460` bước; **7 lượt** dừng ở ống `x = 2866`; **22 lượt** chết sớm trong `≤ 300` bước.
- Trong 20 lượt, **11 lượt** kết thúc ở `x ≈ 3537–3569` sau `1977–2005` bước và không có lượt chạm cờ. Con số 0/20 là mẫu nhỏ: khi chấm 100 lượt, cùng checkpoint này đạt **6/100**, cho thấy 20 lượt không đủ để kết luận `flag_rate = 0`; vì vậy báo cáo dùng 100 lượt làm số liệu chính.
- Các lượt còn lại của 100 lượt dừng rải rác ở `x = 658–936`, `1437–1442`, `1701`, `1895`, `2053–2056`, `2155–2194`, `2271`, `2425–2427`, `2550–2552`, `2655–2685`, `2844–2866`, `3010`.
- JSON: `runs/4-2/chi/evaluation_20.json`, `runs/4-2/chi/evaluation_100.json`.
- Biểu đồ: `figures/chi-x-cuoi-4-2-truoc-sau-shaping.png` (4 panel 20 lượt: baseline 1-1, baseline 1-4, Hiền 1-1 → 4-2 1M, Chi 1-4 shaping → 4-2 1M); `figures/chi-x-cuoi-4-2-100-luot.png` (100 lượt của Chi, thấy rõ 56% dồn vào warp zone); `figures/chi-duong-cong-4-2-shaping.png` (x và flag_rate trong lúc train, thấy rõ Chi vượt cột cờ vào warp zone); và `figures/chi-4-2-ba-net-that-bai.png` (ảnh ống `x ≈ 2866`, warp zone, cột cờ `x ≈ 3161`).

### 5.4 Nút thắt thật sự và tác động của shaping

Khi đối chiếu ảnh cuối lượt với lần chạy 1-1 → 4-2 của Hiền (1M, không shaping), ba mốc sau hiện ra:

1. **Ống/cụm chướng ngại ở `x ≈ 2866`:** Hiền có **10/20 lượt** dừng đúng ở đây sau `300–500` bước. Đây là nút thắt vật lý đầu tiên sau khi đã qua hố đầu màn.
2. **Cột cờ ở `x ≈ 3161`:** lượt thắng duy nhất của Hiền (1/20) kết thúc đúng tại cột cờ, xác nhận vị trí đích của 4-2.
3. **Warp zone ở `x ≈ 3500–3569`:** **11/20** lượt ở lần chấm 20 lượt và **56/100** lượt ở lần chấm 100 lượt của checkpoint shaping 1M đi tới đây, màn hình hiện “WELCOME TO WARP ZONE!”, rồi hết giờ. Đây là một khu vực bí mật có `x` **lớn hơn** cột cờ `x ≈ 3161`.

Vì sao shaping lại đẩy chính sách vào warp zone?

- `progress_bonus = 0,01` thưởng cho mỗi pixel vượt `best_x`. Về mặt tối ưu hóa, đi vào warp zone vẫn làm `x_pos` tăng, nên vẫn được thưởng, dù không chạm cờ.
- `flag_bonus = 10,0` chỉ được cộng khi `info["flag_get"]` đúng; nếu chính sách hiếm khi chạm cột cờ thì tín hiệu này quá thưa để cạnh tranh với phần thưởng tiến độ đều đặn.
- Vì vậy chính sách rơi vào một cực trị địa phương: đi qua ống, nhảy lên phía trên ống, đi tiếp tới warp zone có `x` cao hơn, thay vì hạ xuống chạm cột cờ. `max_no_progress_steps=150` chỉ cắt lượt khi đứng yên; nó không kéo chính sách quay lại cột cờ.
- Bằng chứng định lượng: `flag_rate` train đạt 0,16 ở 782k rồi về 0, trong khi `x_pos` tăng từ 2.715 lên 3.520. Nếu shaping chỉ đơn thuần "thưởng thêm", flag rate đã không giảm trong khi x tăng.
- Tuy vậy, cần đọc con số 100 lượt cho đúng: **6/100 = 6%** của Chi xấp xỉ **1/20 = 5%** của Hiền (1-1 → 4-2, 1M, không shaping). Vì vậy **không có bằng chứng shaping làm giảm flag rate**; điều shaping không làm được là nâng tỷ lệ lên ngưỡng 80%, và nó để lại dấu vết rõ ở 56/100 lượt bị warp zone hút. So sánh 20 lượt (0/20 so với 1/20) là quá nhỏ để kết luận hơn kém.

Đối chiếu với 1-4:

| Màn | Baseline | Sau shaping | Kết luận |
|---|---:|---:|---|
| 1-4 | 17/20; 94/100 | **20/20; 100/100** | Shaping dương, xử lý đúng cụm chết sát rìu và kẹt cuối màn |
| 4-2 | 0/20 (1-1 và 1-4) | 0/20; 6/100 (checkpoint 1M) | Shaping không nâng được lên ngưỡng; 56/100 vẫn bị warp zone hút; 6/100 xấp xỉ 5% của Hiền nên không kết luận shaping làm tệ hơn |

Cần nói rõ giới hạn của kết luận: mỗi bên chỉ có một seed, 4-2 lại khác nguồn chuyển giao (1-4 so với 1-1 của Hiền), lần chạy 4-2 bị dừng ở 3,33M/5M, và 20 lượt là mẫu nhỏ (0/20 không có nghĩa flag rate bằng 0; 100 lượt cho 6/100). Vì vậy không thể kết luận "shaping luôn làm giảm flag rate"; chỉ có thể kết luận **progress bonus theo `x_pos` không phù hợp với bố cục 4-2**, vì tồn tại một nhánh có `x` lớn hơn đích và 56/100 lượt bị hút vào đó.

### 5.5 Kết luận và hướng tiếp

- 4-2 **chưa đạt**: chỉ 6/100 lượt chạm cờ, không đạt ngưỡng 16/20, không có điểm +10; 1-4 vẫn là màn thưởng chính thức của nhóm.
- Nếu còn thời gian, hướng sửa nên nhắm vào việc bỏ "phần thưởng khuyến khích đi xa vô điều kiện":
  1. Bỏ `progress_bonus`, hoặc chỉ thưởng tiến độ đến `x ≈ 3161` rồi dừng.
  2. Phạt/không thưởng khi `x` vượt quá vị trí cờ mà chưa có `flag_get` (phát hiện warp zone).
  3. Thử nguồn 1-1 và không shaping như Hiền (1/20 ở 1M) để có baseline sạch hơn.
  4. Nếu chạy lại, lưu checkpoint quanh 1,0–1,25M (giai đoạn flag train còn 0,09–0,11) và chấm chính thức trước khi chính sách trôi sang warp zone.
- Bài học chung: thưởng tiến độ theo trục `x` là một tín hiệu mạnh nhưng không trung tính; khi màn có đường tắt/đường vòng có `x` lớn hơn đích, nó có thể biến thành mục tiêu sai. Với 1-4, đường tới rìu là đường duy nhất nên shaping dương; với 4-2, warp zone tạo ra một "mục tiêu giả" hấp dẫn hơn.
