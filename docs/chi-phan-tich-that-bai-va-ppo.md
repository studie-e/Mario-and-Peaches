# Phần báo cáo của Chi: Hàm mất mát PPO, Tổng hợp kết quả và Phân tích thất bại

Tài liệu này tổng hợp đầy đủ các phần việc của **Chi** theo phân công trong `ke-hoach-mario-ppo.md` (từ Buổi 2 đến hết Tuần 5 / Buổi 6), giữ nguyên toàn bộ kết quả và mã nguồn đã hoàn thành trước đó. Bản cập nhật ngày 06/12/2026 bổ sung kết quả chấm chính thức màn thưởng `1-4` và kế hoạch màn ngoài danh sách `4-2`.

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

## 4. Mẹo định hình phần thưởng của Chi cho màn 1-4 và kế hoạch chạy Kaggle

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

## 5. Màn ngoài danh sách 4-2 (chuẩn bị cho Buổi 6)

Sau khi 1-4 đã đạt, Chi chuyển sang ứng viên ngoài danh sách `4-2` để lấy tối đa +10 điểm thưởng. `4-2` là màn underground (ống, hố, kẻ địch), **không thay thế** kết quả 1-4.

### 5.1 Thăm dò baseline trên 4-2
- Checkpoint 1-1 (`best_models/1-1/xuat-phat-1-1.pt`): **0/20**, `mean_x_pos = 235,7`; chết ở `x ≈ 197–345` sau `22–39` bước.
- Checkpoint 1-4 shaping của Chi (`runs/1-4/chi/checkpoint_3m.pt`): **0/20**, `mean_x_pos = 215,6`; chết ở `x ≈ 191–350` sau `23–38` bước.
- Nút thắt đầu tiên là hố/ống ngay đầu màn (`x ≈ 200`). Vì vậy shaping cho 4-2 giữ nguyên ba thành phần: thưởng tiến độ theo `best_x`, phạt đứng yên/cắt lượt kẹt, và thưởng chạm cờ.
- JSON baseline: `results/chi-4-2-baseline-20261206/`.

### 5.2 Notebook và cấu hình
- **Notebook:** `notebooks/kaggle_train_chi_4-2.ipynb`
- **Cấu hình:** `configs/chi_4-2_shaping.yaml`
- **Nguồn chuyển giao:** `runs/1-4/chi/checkpoint_3m.pt` (1-4 shaping, 100/100); notebook tự tạo checkpoint chuyển giao bằng `scripts/chuyen_giao.py` (giữ trọng số, đưa `global_step` về 0, optimizer mới).
- **Seed:** `3` (khác seed 2 của 1-4).
- **Ngân sách:** `5.000.000` bước, `num_envs=16`, `num_steps=256`, `gamma=0.99`, `torch_threads=2`; dự kiến ~10 giờ ở 140 sps. Notebook đặt `TIME_LIMIT=10.5h` để chừa ~1,5 giờ cho cài đặt và chấm checkpoint cuối trong giới hạn 12 giờ của Kaggle.
- **Định hình phần thưởng:** giống 1-4 (`flag_bonus=10.0`, `progress_bonus=0.01`, `stall_grace_steps=30`, `stall_penalty=0.05`, `max_no_progress_steps=150`).
- **Đánh giá:** notebook chấm mọi checkpoint bằng 20 lượt `seed=2026`, chọn checkpoint tốt nhất, chấm thêm 100 lượt, ghi video và vẽ `failure_analysis.py` + `ve_do_thi.py`.

### 5.3 Cách kết luận
- Nếu `flag_rate ≥ 0,80` (16/20): 4-2 đạt điểm thưởng; nộp JSON/video/checkpoint và ghi rõ đây là màn ngoài danh sách.
- Nếu `0 < flag_rate < 0,80`: vẫn nộp JSON/video/checkpoint để lấy điểm thưởng một phần (đề tính theo tỉ lệ), đồng thời dùng biểu đồ để tìm nút thắt tiếp theo.
- Nếu `flag_rate = 0`: dùng biểu đồ `chi-x-cuoi-4-2-sau-shaping.png` để tìm nút thắt tiếp theo, rồi mới quyết định chạy thêm hay dừng; không hy sinh thời gian báo cáo và demo 1-4.
