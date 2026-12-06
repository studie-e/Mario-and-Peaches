# Chi — Tuần 5: chốt màn thưởng 1-4 và chuẩn bị màn ngoài danh sách 4-2

Cập nhật: **06/12/2026**. Tài liệu này tóm tắt đúng phần việc của Chi theo `ke-hoach-mario-ppo.md`
(Buổi 5 → Buổi 6), kèm số liệu đã chấm lại bằng lệnh Mục 4.

---

## 1. Màn thưởng đã chốt: 1-4

- Nhóm chọn `1-4` dựa trên kết quả thăm dò 100 lượt, không chọn theo cảm tính:
  - `1-4`: **94/100** (`mean_x ≈ 2253,8`), cao nhất trong 8 màn.
  - `6-1`: 88/100 (`mean_x ≈ 2908,7`).
  - `5-2`: 0/100 (`mean_x ≈ 1595,5`), chết dày ở cụm hố đầu `x ≈ 710–748`.
- `1-4` đã vượt ngưỡng của đề (≥16/20). Baseline `best_models/1-4` đạt **17/20** (0,85) ở 20 lượt
  và **94/100** (0,94) ở 100 lượt.
- Chi chạy thêm một lần chuyển giao + định hình phần thưởng trên `1-4`; checkpoint 3M đạt
  **20/20** và **100/100** theo đúng lệnh Mục 4.

## 2. Việc của Chi trong Tuần 5

### 2.1 Phân tích thất bại trên 1-4

Ba dạng thất bại chính (biểu đồ `figures/chi-x-cuoi-1-4.png`):

1. Chết ở bẫy dung nham / thanh lửa giữa màn: `x ≈ 1297–1299` và `1591`.
2. Chết sát rìu trong phòng Bowser: `x ≈ 2226–2233`, chỉ cách đích ~30 pixel; chiếm 5/6 lượt thua
   trong đánh giá 100 lượt của mô hình tốt nhất.
3. Kẹt/lưỡng lự cuối màn ở checkpoint sớm: `x ≈ 2266–2270` nhưng kéo dài `1454–1481` bước thay vì
   kết thúc trong ~195 bước.

### 2.2 Định hình phần thưởng và kết quả

`CastleRewardShaping` (chỉ bật trong `if not eval_mode:` của `make_env`):

| Thành phần | Tham số | Mục tiêu |
|---|---|---|
| Thưởng chạm cờ/rìu | `shaping_flag_bonus = 10.0` | Khuyến khích vượt Bowser về đích |
| Thưởng tiến độ | `shaping_progress_bonus = 0.01` | Thưởng mỗi pixel vượt `best_x`, không thưởng khi đi lùi |
| Phạt đứng yên | `shaping_stall_grace_steps = 30`, `shaping_stall_penalty = 0.05` | Giảm lưỡng lự |
| Cắt lượt kẹt | `max_no_progress_steps = 150` | Cắt bằng `truncated=True` để GAE bootstrap đúng |

Lần chạy: `runs/1-4/chi/` — chuyển giao từ `best_models/1-1/xuat-phat-1-1.pt`, `gamma=0.99`,
`seed=2`, `num_envs=16`, `num_steps=256`, `torch_threads=2`, `total_steps=3.000.000`.

Kết quả chấm đúng Mục 4 (`--seed 2026`):

| Chỉ số | Baseline `best_models/1-4` | Chi shaping (`runs/1-4/chi`) |
|---|---:|---:|
| 20 lượt | 17/20 = 0,85 | **20/20 = 1,00** |
| 100 lượt | 94/100 = 0,94 | **100/100 = 1,00** |
| `mean_x_pos` 100 lượt | 2253,77 | 2252,86 |
| Số bước mỗi lượt | 140–205 | 189–190 |

- Không còn lượt chết ở cụm `x ≈ 2231–2233`, không còn lượt kẹt >1400 bước.
- JSON: `runs/1-4/chi/evaluation_20.json`, `runs/1-4/chi/evaluation_100.json`.
- Video demo: `runs/1-4/chi/1-4-demo.mp4` (chạy 20 lượt, seed 2026).
- Biểu đồ: `figures/chi-x-cuoi-1-4-truoc-sau-shaping.png`,
  `figures/chi-x-cuoi-1-4-sau-shaping.png`.
- Lưu ý khi viết báo cáo: mỗi bên mới có một seed, nên ghi "bằng chứng mạnh" thay vì khẳng định
  shaping luôn tốt hơn cho mọi seed.

### 2.3 Chuyển sang màn ngoài danh sách 4-2

`4-2` là màn underground, nằm ngoài danh sách màn thưởng, chỉ tính **+10 điểm thưởng** và không
thay thế kết quả `1-4`.

Thăm dò baseline trên `4-2` (20 lượt, seed 2026):

| Checkpoint nguồn | `flag_rate` | `mean_x_pos` | Nơi chết |
|---|---:|---:|---|
| `best_models/1-1/xuat-phat-1-1.pt` | 0/20 | 235,7 | `x ≈ 197–345`, sau 22–39 bước |
| `runs/1-4/chi/checkpoint_3m.pt` | 0/20 | 215,6 | `x ≈ 191–350`, sau 23–38 bước |

Nút thắt đầu tiên là hố/ống ngay đầu màn (`x ≈ 200`). Kế hoạch:

- **Notebook:** `notebooks/kaggle_train_chi_4-2.ipynb`
- **Cấu hình:** `configs/chi_4-2_shaping.yaml`
- **Nguồn:** checkpoint `1-4` shaping của Chi (`runs/1-4/chi/checkpoint_3m.pt`, 100/100),
  tạo checkpoint chuyển giao bằng `scripts/chuyen_giao.py`.
- **Seed:** `3` (khác seed 2 của 1-4).
- **Ngân sách:** 5M bước, 16 môi trường × 256 bước, `gamma=0.99`, `torch_threads=2`; dự kiến
  ~10 giờ ở 140 sps. Notebook đặt `TIME_LIMIT=10.5h` để chừa ~1,5 giờ cho cài đặt và chấm cuối
  trong giới hạn 12 giờ của Kaggle.
- **Shaping:** giữ nguyên ba thành phần như 1-4.
- **Đánh giá:** chấm mọi checkpoint 20 lượt seed 2026, chọn tốt nhất, chấm thêm 100 lượt, ghi
  video và vẽ biểu đồ x cuối lượt + đường cong học.

## 3. Checklist trước khi kết thúc Tuần 5

- [x] Chốt `1-4` làm màn thưởng và ghi số liệu 100 lượt.
- [x] Chấm checkpoint shaping `1-4` bằng lệnh Mục 4 (20 và 100 lượt).
- [x] Vẽ biểu đồ trước/sau shaping và lưu video demo.
- [x] Thăm dò baseline `4-2` bằng hai checkpoint (1-1 và 1-4).
- [x] Viết notebook Kaggle và config cho `4-2`.
- [ ] Chạy notebook `4-2` trên Kaggle, điền kết quả vào `docs/chi-phan-tich-that-bai-va-ppo.md`.
- [ ] Nếu `4-2` đạt ≥16/20: chạy `python scripts/cham_diem.py --level 4-2 --nop <checkpoint>`
      và cập nhật báo cáo mục "màn ngoài danh sách".
- [ ] Nếu `0 < flag_rate < 0,80`: vẫn nộp JSON/video/checkpoint để lấy điểm thưởng một phần
      (đề tính theo tỉ lệ).
- [ ] Nếu `4-2` chưa đạt: dùng biểu đồ x cuối lượt để tìm nút thắt, quyết định chạy thêm hay dừng;
      không hy sinh thời gian báo cáo/demo 1-4.

## 4. Lệnh tái tạo nhanh

```bash
# Chấm lại 1-4 shaping (đúng Mục 4)
python -m mario_ppo.evaluate --ckpt runs/1-4/chi/checkpoint_3m.pt --level 1-4 \
  --episodes 20 --seed 2026 --out runs/1-4/chi/evaluation_20.json
python -m mario_ppo.evaluate --ckpt runs/1-4/chi/checkpoint_3m.pt --level 1-4 \
  --episodes 100 --seed 2026 --out runs/1-4/chi/evaluation_100.json

# Vẽ biểu đồ trước/sau
python scripts/failure_analysis.py best_models/1-4/evaluation_100.json \
  runs/1-4/chi/evaluation_100.json --out figures/chi-x-cuoi-1-4-truoc-sau-shaping.png \
  --bin-width 80 --flag-x 2258

# Tạo checkpoint chuyển giao cho 4-2 (nếu chạy tay, không dùng notebook)
python scripts/chuyen_giao.py runs/1-4/chi/checkpoint_3m.pt checkpoints/xuat-phat-4-2.pt
python -m mario_ppo.train --config configs/chi_4-2_shaping.yaml level=4-2 seed=3 \
  resume=checkpoints/xuat-phat-4-2.pt algo.total_steps=5000000
```
