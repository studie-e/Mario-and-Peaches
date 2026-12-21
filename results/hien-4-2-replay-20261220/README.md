# Hiền · Màn 4-2 · Kiểm tra trước khi train A/B/C

**Mario dành 71,7% số bước đánh giá ở dải warp.** Trên hai lượt mẫu, phần thưởng đến sớm trên đường vào warp khiến đường này vẫn có tổng thưởng chiết khấu cao hơn ngay cả khi bỏ hẳn bonus kỷ lục x. Nhóm cần kiểm tra thêm ảnh hưởng của thưởng x cơ sở và thời điểm nhận thưởng cờ.

## 1. Đối chiếu 100 lượt của Chi

Đã phát lại [checkpoint 1.003.520 bước](../../runs/4-2/chi/checkpoint_1m.pt), seed 2026. Cả 100 lượt khớp số NOOP, số bước tác tử và x cuối với [JSON gốc](../../runs/4-2/chi/evaluation_100.json). Tổng số lượt chạm cờ theo `flag_get` khớp ở **6/100**. JSON cũ chỉ lưu tỷ lệ thắng chung.

| Câu hỏi | Số liệu từ [replay.csv](replay.csv) | Tỷ lệ |
|---|---:|---:|
| Bao nhiêu lượt kết thúc trong dải warp? | 56 / 100 lượt | 56,0% |
| Các lượt đó chiếm bao nhiêu bước, kể cả đường tới warp? | 111.427 / 127.592 bước | 87,3% |
| Bao nhiêu bước có x sau hành động nằm trong [3.518, 3.569]? | 91.523 / 127.592 bước | **71,7%** |

Chênh lệch là 19.904 bước ngoài dải trong 56 lượt trên. Cả 44 lượt còn lại đều có 0 bước trong dải. Đây là cách nhận diện theo tọa độ. Mẫu số bỏ NOOP đầu lượt. Khi train có luật cắt sớm nên cần tính lại tỷ lệ từ log train.

Để phát song song trên CPU, [script](../../scripts/replay_4_2.py) dùng độ dài từng lượt trong JSON để đặt trạng thái RNG Torch đầu lượt. Sau đó model tự lấy mẫu từng hành động đến khi môi trường kết thúc hoặc đạt 3.000 bước. Đây là phép tái hiện bộ cũ, chưa có seed đánh giá mới. Chạy riêng [lượt đầu bằng bộ chấm gốc](recheck-first.json) cũng cho 26 NOOP, 221 bước, x cuối 2.055.

## 2. Vì sao đi xa hơn lại trượt cờ?

Các ảnh lấy ngay sau bước lần đầu vượt từng mốc. Ở giữa bảng, Mario ở trên trần trong lượt 2 và ở đường dưới trong lượt 21. Hai lượt có cùng mốc so sánh nhưng hình ảnh và trạng thái khác nhau.

| Đường đi | x ≥ 2.700 | x ≥ 2.866 | x ≥ 3.000 |
|---|---|---|---|
| [Lượt 2 · Warp](trace-2.csv) | ![Bước 267](episode-2-step-267.png) | ![Bước 282](episode-2-step-282.png) | ![Bước 293](episode-2-step-293.png) |
| [Lượt 21 · Cờ](trace-21.csv) | ![Bước 279](episode-21-step-279.png) | ![Bước 293](episode-21-step-293.png) | ![Bước 314](episode-21-step-314.png) |

Lượt 2 kết thúc ở x = 3.567 sau 2.000 bước đánh giá. Khi áp luật train, lượt này bị cắt tại bước 510 sau 150 bước không phá kỷ lục. Lượt 21 lấy cờ ở x = 3.161 tại bước 422. Đã phát lại hành động để đối chiếu x và thưởng gốc từng bước. Tổng tích lũy A, B và thời điểm kết thúc khớp với `CastleRewardShaping`. C mới được mô phỏng trên dữ liệu đã lưu.

| Cấu hình | Cả lượt, warp / cờ | Từ x ≥ 2.700, warp / cờ | Cùng đoạn, γ = 0,99, warp / cờ |
|---|---:|---:|---:|
| A · Bỏ bonus kỷ lục | 108,33 / 112,72 | 21,47 / 25,25 | **18,14** / 12,33 |
| B · Cộng 0,01 mỗi pixel kỷ lục hợp lệ | 143,60 / 143,93 | 30,20 / 29,87 | **24,07** / 15,44 |
| C · Giới hạn bonus tới x = 3.161 | 139,54 / 143,93 | 26,14 / 29,87 | **21,97** / 15,44 |

**Điểm đáng chú ý nằm ở A và C.** Cùng đoạn từ x ≥ 2.700, đường lấy cờ dẫn trước khi cộng thẳng. Thứ tự đảo lại khi chiết khấu. Riêng +10 khi lấy cờ đến sau 143 bước nên chỉ còn đóng góp 10 × 0,99¹⁴³ ≈ 2,38 quy về bước 279. Giới hạn bonus ở C làm giảm khoảng 2,10 điểm chiết khấu của đường warp so với B, vẫn chưa đảo thứ tự.

![So sánh thưởng tích lũy cả lượt và thưởng chiết khấu từ mốc chung](rewards.png)

Hai cột đầu cộng thưởng trực tiếp. Cột cuối tính từ bước đầu tiên t₀ đạt mốc, kể cả thưởng bước đó, với hệ số 0,99^(t − t₀). Cả ba giữ thưởng x cơ sở, +10 khi lấy cờ và phạt 0,05 mỗi bước kẹt sau 30 bước. Tổng này tính trước chuẩn hóa, chưa cộng dự báo của critic khi bị cắt. Hai ví dụ chưa đủ để kết luận bonus gây ra hành vi đi vào warp hoặc chọn cấu hình thắng.

Các tệp `trace-*.csv` lưu hành động, x, từng thành phần vector và thưởng cơ sở. Ghép theo bước với [thưởng lượt 2](rewards-2.csv) và [thưởng lượt 21](rewards-21.csv) để kiểm tra phần cộng thêm, phạt và thời điểm cắt.

## 3. Kiểm tra log train

[Cấu hình thử A](smoke-A/config.yaml) dùng seed 11, 16 môi trường × 256 bước, 2 luồng Torch, γ cho GAE và chuẩn hóa đều bằng 0,99. Đã đối chiếu trọng số với [nguồn 1-4](../../best_models/1-4/selected-20261204/checkpoint.pt), Adam mới và bước 0.

- [253 lượt hoàn tất](smoke-A/episodes.csv) trong 8.192 bước đều kết thúc không cờ, x cuối lớn nhất 1.170. [Hai rollout](smoke-A/warp_steps.csv) có 0 bước ở warp. Test môi trường giả kiểm tra riêng lượt cắt vì kẹt, bước cuối khi tự reset và lượt kéo qua hai rollout.
- Tính lại trung bình 100 lượt gần nhất ở bước 4.096 và 8.192 khớp [progress.csv](smoke-A/progress.csv) sau làm tròn. Lợi tức lần lượt là 4,690 và 5,632. [Chấm lại mốc 8.192](smoke-A/recheck-8192.json) bằng seed 11002 cho x = 262, khớp [evals.csv](smoke-A/evals.csv).
- Trong mỗi thư mục train, nhận diện lượt bằng `start_step, env_id, episode`. `global_step` tính sau khi cả nhóm môi trường bước cùng lúc. `raw_return` gồm shaping trước chuẩn hóa. `reason` phân biệt `flag`, `terminal_no_flag`, `no_progress` và `truncated`. Dùng tổng `warp_steps` chia tổng `steps` trong `warp_steps.csv` để tính cả lượt chưa kết thúc.

**Buổi kế tiếp** kiểm tra cap và log từng khoản thưởng của Chi trước khi chạy A/B/C seed 11 theo [kế hoạch](../../ke-hoach-thuc-nghiem-ppo.md). Khởi động lại từ nguồn 1-4 cho cả ba vì lịch giảm learning rate của lần thử 8.192 bước đã khác lịch 1M.

## 4. Tái hiện trên Ubuntu

Chạy từ gốc repo trong môi trường Python của dự án. Dùng thư mục mới cho mỗi lần chạy. Vẽ hình cần Matplotlib.

~~~bash
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests
sha256sum runs/4-2/chi/checkpoint_1m.pt best_models/1-4/selected-20261204/checkpoint.pt
python scripts/replay_4_2.py --workers 8 --out tmp/replay42
python scripts/compare_4_2_rewards.py tmp/replay42 --plot
python -m mario_ppo.evaluate --ckpt runs/4-2/chi/checkpoint_1m.pt --level 4-2 --episodes 1 --seed 2026
python scripts/chuyen_giao.py best_models/1-4/selected-20261204/checkpoint.pt tmp/exp42-start.pt
python -m mario_ppo.train --config results/hien-4-2-replay-20261220/smoke-A/config.yaml \
  resume=tmp/exp42-start.pt run_dir=tmp/exp42-smoke
python -m mario_ppo.evaluate --ckpt tmp/exp42-smoke/checkpoints/step_000008192.pt \
  --level 4-2 --episodes 1 --seed 11002
~~~

| Tệp | SHA-256 |
|---|---|
| Chi 4-2 1M | `3334aaa72a02b73a6fc025c45ca473056efbc73a95ec5ebab4a3cdb12213a977` |
| Nguồn 1-4 | `8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191` |
