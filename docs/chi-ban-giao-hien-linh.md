# Chi — bàn giao nội dung báo cáo (Hiền) và slide (Linh)

Cập nhật: **09/12/2026**. Tài liệu này chỉ tóm tắt phần Chi cần gửi; bản đầy đủ ở
`docs/chi-phan-tich-that-bai-va-ppo.md` và `docs/chi-trinh-bay-va-hoi-dap.md`.

---

## 1. Gửi Hiền — nội dung báo cáo (khoảng 1 trang)

### 1.1. Màn thưởng 1-4: shaping dương

- Baseline `best_models/1-4`: **17/20** (0,85) và **94/100** (0,94).
- Chi thêm `CastleRewardShaping` (chỉ bật khi train): **20/20** (1,00) và **100/100** (1,00);
  `mean_x_pos = 2252,86` ở 100 lượt.
- Ba dạng thất bại trước shaping:
  1. chết ở bẫy dung nham/thanh lửa `x ≈ 1297–1299`, `1591`;
  2. chết sát rìu Bowser `x ≈ 2226–2233` (5/6 lượt thua của baseline 100 lượt);
  3. kẹt/lưỡng lự cuối màn `x ≈ 2266–2270`, kéo dài `1454–1481` bước ở checkpoint 500k.
- Sau shaping, không còn cụm chết sát rìu và không còn lượt kẹt >1400 bước; mọi lượt kết thúc ở
  `x ≈ 2244–2256` sau `189–190` bước.
- **Caveat:** mỗi bên mới có một seed, nên viết "bằng chứng mạnh", không khẳng định cho mọi seed.

### 1.2. Màn ngoài danh sách 4-2: shaping âm, không đạt +10

- Baseline 1-1 và 1-4 đều **0/20**; chết ở hố/ống đầu màn `x ≈ 200` sau `22–39` bước.
- Chi chuyển giao từ 1-4 shaping + tiếp tục shaping, seed 3, chạy 5M dự kiến; thực tế dừng ở
  **3.325.952** bước (10,5 giờ). Repo chỉ còn `checkpoint_1m.pt` (`1.003.520` bước).
- Chấm chính thức checkpoint 1M: **0/20** ở 20 lượt và **6/100** ở 100 lượt;
  `mean_x_pos = 2819,65` (20L) / `3035,83` (100L).
- Trong 100 lượt: **56 lượt** đi vào màn hình "WELCOME TO WARP ZONE!" ở `x ≈ 3518–3569` rồi hết giờ;
  **6 lượt** chạm cờ ở `x ≈ 3161`; **7 lượt** dừng ở ống `x ≈ 2866`. Trong 20 lượt, 11 lượt đi vào
  warp zone và không có lượt chạm cờ — 0/20 là mẫu nhỏ, không có nghĩa flag rate bằng 0.
- Đối chiếu: Hiền dùng 1-1 → 4-2 (1M, không shaping) được **1/20 = 5%**; lượt thắng chạm cờ ở
  `x ≈ 3161`, còn **10/20** dừng ở ống `x ≈ 2866`.
- Diễn biến train: `flag_rate` đạt đỉnh **0,16** ở 782k rồi về **0**; `x_pos` vẫn tăng từ 2.715 lên
  3.520. Nguyên nhân: `progress_bonus` thưởng theo `x`, mà warp zone có `x ≈ 3500–3569` lớn hơn
  cột cờ `x ≈ 3161`; chính sách chọn nhánh có `x` cao thay vì chạm cờ (reward hacking).
- **Kết luận:** 4-2 chưa đạt (6/100 < 80%), không nộp thay 1-4, không có +10. 6% của Chi xấp xỉ 5%
  của Hiền nên **không có bằng chứng shaping làm tệ hơn**, nhưng shaping cũng không nâng được lên
  ngưỡng và để lại 56% lượt bị warp zone hút. Nếu làm tiếp: bỏ/cắt `progress_bonus`, phạt vùng `x`
  vượt quá cột cờ, hoặc thử nguồn 1-1/1-2 không shaping.
- **Caveat:** một seed mỗi bên; 4-2 khác nguồn và dừng ở 3,33M/5M; 20 lượt là mẫu nhỏ. Chỉ kết luận
  "progress bonus không hợp bố cục 4-2", không kết luận shaping luôn xấu.

### 1.3. Câu chốt nên đưa vào phần "Phân tích thất bại"

> Định hình phần thưởng có tác dụng khi tín hiệu tiến độ trùng với đường tới đích. Ở 1-4, thưởng
> `x` và thưởng chạm rìu cùng hướng nên kết quả tăng từ 17/20 lên 20/20 và 94/100 lên 100/100.
> Ở 4-2, warp zone có `x` lớn hơn cột cờ nên thưởng tiến độ lại kéo chính sách ra khỏi đích: flag
> train đạt 0,16 rồi về 0 trong khi `x` vẫn tăng; 100 lượt chỉ chạm cờ 6 lần và 56 lượt hết giờ ở
> warp zone. Đây là ví dụ reward hacking, và là lý do nhóm dừng 4-2 thay vì hy sinh thời gian
> báo cáo/demo 1-4.

### 1.4. Tệp số liệu để dẫn trong báo cáo

- 1-4: `runs/1-4/chi/evaluation_20.json`, `runs/1-4/chi/evaluation_100.json`,
  `figures/chi-x-cuoi-1-4-truoc-sau-shaping.png`, video `runs/1-4/chi/1-4-demo.mp4` (local).
- 4-2: `runs/4-2/chi/evaluation_20.json`, `runs/4-2/chi/evaluation_100.json`,
  `runs/4-2/chi/progress.csv`, `figures/chi-x-cuoi-4-2-truoc-sau-shaping.png`,
  `figures/chi-x-cuoi-4-2-100-luot.png`, `figures/chi-duong-cong-4-2-shaping.png`,
  `figures/chi-4-2-ba-net-that-bai.png`.
- Tham khảo 4-2 của Hiền: `runs/4-2/hien-transfer-seed1-1m/step_001003520_20.json`.

### 1.5. Ghi chú đã cập nhật trong báo cáo của Hiền

- `docs/bao-cao-phan-hien.md` đã ghi nhận 2-4 lên 3M: **20/20** và **98/100** (seed đánh giá
  2026, bước 3.002.368), so với 18/20 và 88/100 ở mốc 1M; checkpoint
  `best_models/2-4/checkpoint_3m.pt`.
- Bảng kết quả 1-4 của Hiền giữ nguyên (98/100 ở 5M), không ảnh hưởng phần 1-4 của nhóm.

---

## 2. Gửi Linh — nội dung slide (2–3 slide, khoảng 2–2,5 phút)

### Slide 1 — Phân tích thất bại trên 1-4 (khoảng 1 phút)

**Tiêu đề gợi ý:** *Phân tích thất bại: từ vị trí chết đến định hình phần thưởng*

**Bullet chính:**
- 5-2: 0/100, chết dày ở hố đầu `x ≈ 710–748`; 6-1: 88/100; nhóm chọn 1-4 vì 94/100.
- Ba dạng thất bại của 1-4:
  - bẫy lửa/dung nham `x ≈ 1297–1299`, `1591`;
  - sát rìu Bowser `x ≈ 2226–2233` (5/6 lượt thua của baseline 100 lượt);
  - kẹt cuối màn `x ≈ 2266–2270`, tới 1454–1481 bước.
- Hình: `figures/chi-x-cuoi-1-4.png` và `figures/chi-x-cuoi-1-4-truoc-sau-shaping.png`.

### Slide 2 — Shaping và demo 1-4 (khoảng 1–1,5 phút)

**Tiêu đề gợi ý:** *CastleRewardShaping: 20/20 và 100/100*

**Bullet chính:**
- Wrapper chỉ bật trong `if not eval_mode:`; ba thành phần: `flag_bonus=10,0`,
  `progress_bonus=0,01/px`, phạt đứng yên sau 30 bước + cắt lượt sau 150 bước không tiến.
- Kết quả: 20/20 và 100/100 (baseline 17/20, 94/100); không còn chết sát rìu, không còn kẹt >1400 bước.
- Mở video `runs/1-4/chi/1-4-demo.mp4` (20 lượt, seed 2026), chỉ vào đoạn nhảy qua thanh lửa và
  chạm rìu.
- Hình: `figures/chi-x-cuoi-1-4-sau-shaping.png`.

### Slide 3 — 4-2: bài học shaping bị "hack" (khoảng 30–40 giây, nếu còn giờ)

**Tiêu đề gợi ý:** *4-2: khi thưởng tiến độ kéo chính sách ra khỏi đích*

**Bullet chính:**
- 4-2 ngoài danh sách, chỉ +10; baseline 1-1/1-4 đều 0/20 ở hố đầu `x ≈ 200`.
- Hiền 1-1 → 4-2 1M: 1/20; cờ ở `x ≈ 3161`, 10/20 dừng ở ống `x ≈ 2866`.
- Chi 1-4 shaping → 4-2 1M: **0/20** ở 20 lượt, **6/100** ở 100 lượt; **56/100** vào warp zone
  `x ≈ 3518–3569` rồi hết giờ; 6/100 chạm cờ `x ≈ 3161`; train 3,33M có `x ≈ 3520` nhưng flag 0
  (đỉnh 0,16 ở 782k).
- Đọc đúng: 6% xấp xỉ 5% của Hiền (1/20) nên không có bằng chứng shaping làm tệ hơn; nhưng 6% vẫn
  xa ngưỡng 80% và 56% lượt bị warp zone hút.
- Kết luận: progress bonus thưởng `x`, nhưng warp zone có `x` lớn hơn cột cờ → reward hacking;
  4-2 chưa đạt, không thay thế 1-4. Nếu làm tiếp phải bỏ/cắt progress bonus hoặc phạt vùng vượt cờ.
- Hình: `figures/chi-duong-cong-4-2-shaping.png`,
  `figures/chi-x-cuoi-4-2-100-luot.png`, `figures/chi-x-cuoi-4-2-truoc-sau-shaping.png`,
  `figures/chi-4-2-ba-net-that-bai.png`.

**Thứ tự trình bày:** Slide 1 → Slide 2 (demo) → Slide 3 nếu còn giờ. Nếu hết giờ, bỏ Slide 3 và
chỉ nói một câu: "4-2 em đã thử nhưng shaping bị warp zone hack, nhóm quyết định giữ 1-4."

---

## 3. Câu hỏi dự phòng Riêng cho phần 4-2

- **"Vì sao không nộp 4-2?"** Vì 0/20 ở 20 lượt và 6/100 ở 100 lượt, không đạt ngưỡng 16/20;
  4-2 chỉ là điểm thưởng, không thay thế 1-4.
- **"Có phải shaping làm hỏng 4-2?"** Không có bằng chứng shaping làm giảm flag rate: 6/100 = 6%
  xấp xỉ 1/20 = 5% của Hiền. Nhưng 56/100 lượt bị warp zone hút và chuỗi `flag` train giảm trong khi
  `x` tăng là bằng chứng mạnh cho việc progress bonus bị "hack" bởi nhánh có `x` cao hơn đích.
  Vì một seed và khác nguồn, chỉ kết luận "progress bonus không hợp bố cục 4-2".
- **"Nếu chạy lại thì sửa gì?"** Bỏ/cắt `progress_bonus`, phạt `x` vượt quá `x ≈ 3161` khi chưa
  `flag_get`, hoặc thử nguồn 1-1/1-2 không shaping; lưu checkpoint quanh 1,0–1,25M và chấm ngay.
