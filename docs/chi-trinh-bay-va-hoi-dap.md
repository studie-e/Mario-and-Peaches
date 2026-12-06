# Kịch bản trình bày và ôn tập hỏi đáp cho Chi (Buổi 6)

Theo `ke-hoach-mario-ppo.md`, tổng thời gian trình bày của cả nhóm là **10 phút**, tiếp theo là **5 phút hỏi đáp** (mỗi thành viên đều có thể bị hỏi về GAE, mục tiêu cắt PPO, `approx_kl`, `clipfrac`). Phần của Chi dài khoảng **2 – 2,5 phút** gồm 2 mảng: **Phân tích thất bại** và **Demo màn thưởng (1-4)**.

---

## 1. Dàn ý slide phần của Chi (gợi ý 2–3 slide)

### Slide 1: Phân tích thất bại — Biểu đồ `x_pos` cuối lượt
- **Hình minh họa:** `figures/chi-x-cuoi-1-4.png` và `figures/chi-x-cuoi-1-4-truoc-sau-shaping.png` (tóm tắt nhanh `figures/chi-x-cuoi-5-2-6-1.png` nếu cần giải thích lý do loại 5-2, chọn 1-4).
- **Ý chính cần nói (~1 phút):**
  - Ở bước thăm dò màn thưởng của em: màn `5-2` đạt `0/100` (`mean_x = 1595,5`, chết dày ở cụm hố đầu `x ≈ 710–748`), màn `6-1` đạt `88/100` (`mean_x = 2908,7`). Nhóm tổng hợp toàn bộ kết quả 100 lượt và chọn `1-4` vì đạt tỷ lệ chạm cờ cao nhất (`94/100`).
  - Khi dùng `scripts/failure_analysis.py` vẽ phân bố vị trí `x_pos` cuối lượt trên màn `1-4`, em phát hiện **3 dạng thất bại chính**:
    1. Chết ở vùng bẫy dung nham / thanh lửa giữa màn (`x ≈ 1297–1299` và `1591`).
    2. Chết ngay trước rìu ở phòng Bowser (`x ≈ 2226–2233`, chỉ cách đích ~30 pixel; chiếm `5/6` lượt thua trong đánh giá 100 lượt của mô hình tốt nhất).
    3. Một số lượt ở checkpoint sớm (500k của lần thăm dò) bị chần chừ/kẹt cuối màn tới `1454–1481` bước thay vì kết thúc trong `~195` bước.
  - **Sau khi áp dụng shaping:** checkpoint 3M của em đạt **20/20** (20 lượt) và **100/100** (100 lượt) theo đúng lệnh Mục 4; `mean_x = 2252,9`; mọi lượt kết thúc trong `189–190` bước. Biểu đồ trước/sau cho thấy cụm chết `x ≈ 2231–2233` và các lượt kẹt cuối màn biến mất.

### Slide 2: Hướng xử lý bằng định hình phần thưởng & Demo màn 1-4
- **Hình minh họa / Video:** Ảnh cấu trúc `CastleRewardShaping` + biểu đồ sau shaping (`figures/chi-x-cuoi-1-4-sau-shaping.png`) + **chạy video demo `runs/1-4/chi/1-4-demo.mp4`**.
- **Ý chính cần nói (~1 – 1,5 phút):**
  - Dựa vào 3 lỗi trên, em cài `CastleRewardShaping` (chỉ bật trong `if not eval_mode:` để giữ nguyên giao thức chấm của đề):
    - Thưởng chạm rìu (`+10,0`) để khuyến khích vượt Bowser về đích.
    - Thưởng tiến độ theo kỷ lục `best_x` (`+0,01/px`), không thưởng khi đi lùi.
    - Phạt nhẹ khi đứng yên quá `30` bước và cắt lượt (`truncated=True`) nếu không tiến sau `150` bước.
  - Kết quả: **20/20** và **100/100** theo lệnh Mục 4, so với baseline `17/20` và `94/100`; không còn lượt chết sát rìu hay kẹt cuối màn.
  - Mở video demo màn `1-4` chạy từ checkpoint đánh giá theo chuẩn Mục 4 (`20` lượt, `seed=2026`), chỉ ra cách Mario giữ nhịp nhảy qua thanh lửa và nhảy qua Bowser chạm rìu.

### Slide 3 (nếu còn thời gian): Màn ngoài danh sách 4-2
- **Hình minh họa:** `notebooks/kaggle_train_chi_4-2.ipynb`, `configs/chi_4-2_shaping.yaml`.
- **Ý chính (~30 giây):** 1-4 đã đạt nên nhóm thử thêm `4-2` để lấy điểm thưởng. Hai checkpoint 1-1 và 1-4 đều `0/20` trên 4-2 vì chết ở hố đầu màn `x ≈ 200`; em dùng học chuyển giao từ 1-4 shaping, seed 3, tiếp tục shaping và chạy 5M bước trên Kaggle. Kết quả 4-2 chỉ là điểm thưởng, không thay thế 1-4.

---

## 2. Bộ câu hỏi & trả lời mẫu cho phần hỏi đáp 5 phút

1. **Hỏi: GAE phân biệt `terminated` và `truncated` như thế nào?**
   - **Đáp:**
     - `terminated = 1` là lượt kết thúc thật (Mario chết hoặc chạm cờ/rìu): giá trị tương lai bằng `0`, nên nhân $(1 - \text{terminated}_t)$ vào giá trị kế tiếp trong $\delta_t = r_t + \gamma (1 - \text{terminated}_t) V_{\text{next}} - V(s_t)$, và cắt truy hồi $A_t$ bằng $(1 - \text{terminated}_t)$.
     - `truncated = 1` là lượt bị cắt nhân tạo (hết `max_steps` hoặc `max_no_progress_steps`): trạng thái sau bước cắt vẫn có giá trị tương lai, nên phải bootstrap $V_{\text{next}}$ bằng `final_values[t]` (giá trị critic tại quan sát cuối trước khi auto-reset, lấy từ `info["final_obs"]`), **nhưng vẫn cắt truy hồi** $(1 - \text{truncated}_t)$ ở bước kế trong bộ đệm vì bước $t+1$ thuộc một lượt mới hoàn toàn.

2. **Hỏi: Vì sao PPO cần mục tiêu cắt (`clipped_policy_loss`)? Điều gì xảy ra ở hai trường hợp $A > 0$ và $A < 0$?**
   - **Đáp:** Để giới hạn mỗi lần cập nhật nhiều epoch không đẩy chính sách mới $\pi_\theta$ đi quá xa chính sách thu dữ liệu $\pi_{\theta_{\text{old}}}$, tránh sụp đổ hiệu năng.
   - Với $A > 0$, hàm $\min(r A, \text{clip}(r, 1-\epsilon, 1+\epsilon) A)$ dừng tăng lợi ích khi $r > 1+\epsilon$, không thưởng thêm cho việc tăng xác suất quá mạnh. Với $A < 0$, nó chặn dưới khi $r < 1-\epsilon$, không phạt quá tay để đẩy xác suất về 0.

3. **Hỏi: `approx_kl` và `clipfrac` đo điều gì, khi nào là bất thường?**
   - **Đáp:**
     - `approx_kl = mean((ratio - 1) - log_ratio)` xấp xỉ độ phân kỳ KL giữa chính sách cũ và mới trên mini-batch (luôn $\ge 0$); nếu liên tục cao bất thường nghĩa là mỗi bước gradient làm chính sách đổi quá mạnh.
     - `clipfrac` là tỷ lệ mẫu có $|r - 1| > \epsilon$ (bị kích hoạt cơ chế cắt); nếu tăng vọt (ví dụ $> 0{,}3$ kéo dài) cho thấy `lr` quá lớn hoặc dữ liệu cập nhật lệch mạnh. (Trong thực nghiệm chuyển giao `5-2`, `6-1`, `1-4`, bước đầu có vọt `approx_kl ≈ 0,05–0,16` do critic mới khởi tạo rồi giảm dần về `< 0,01` nhờ `anneal_lr`).

4. **Hỏi: Tại sao khi thêm `CastleRewardShaping` không vi phạm quy định đánh giá của đề?**
   - **Đáp:** Wrapper chỉ được gắn trong khối `if not eval_mode:` của `make_env` (`mario_ppo/env.py`). Khi giảng viên hoặc `mario_ppo.evaluate` chạy chấm điểm (`eval_mode=True`), mọi mẹo huấn luyện, `RandomNoopStart` và `NormalizeReward` đều tắt; đầu vào của mạng vẫn chỉ là 4 khung hình xám $84 \times 84$.

5. **Hỏi: Vì sao chọn `1-4` làm màn thưởng, và vì sao `4-2` chỉ là màn ngoài danh sách?**
   - **Đáp:** Nhóm chọn `1-4` vì trong 8 màn thăm dò, `1-4` có tỷ lệ chạm cờ cao nhất trên 100 lượt (`94/100`), cao hơn `6-1` (`88/100`) và `5-2` (`0/100`). `4-2` không nằm trong danh sách màn thưởng của đề nên chỉ được tính điểm thưởng (+10), không thay thế hạng mục C. Vì vậy thứ tự ưu tiên là: chốt 1-4 → báo cáo → mới thử 4-2.

6. **Hỏi: Vì sao chuyển giao từ `1-4` sang `4-2` dù hai màn khác kiểu (lâu đài so với underground)?**
   - **Đáp:** `1-4` là checkpoint mạnh nhất và gần nhất về độ khó (màn cuối world, nhiều bẫy), trong khi checkpoint `1-1` chỉ học màn đầu. Thăm dò cho thấy cả hai đều `0/20` trên `4-2`, nên nhóm chọn `1-4` vì nó đã học các kỹ năng nhảy/tránh bẫy tốt hơn; phần còn lại là học lại bố cục underground ở đoạn đầu. Nếu `4-2` không tiến bộ, nhóm quay lại thử nguồn `1-2` (cùng kiểu underground) hoặc chạy từ đầu.
