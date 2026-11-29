# Hiền: kết luận thí nghiệm PPO màn 1-2 ngày 29/11/2026

## Thiết kế

Nguồn: model Cúc màn 1-1, bản chuyển giao `best_models/1-1/xuat-phat-1-1.pt` (bước 0, optimizer mới). Cùng seed train 1, CPU, 16 môi trường, 2 luồng Torch, 256 bước/môi trường, batch 4096, ngân sách 1 triệu bước; checkpoint cuối thực tế 1.003.520 bước. Mỗi biến thể chỉ đổi một tham số so với baseline. PPO, mạng, tập hành động và script đánh giá giữ nguyên theo đề.

Baseline được train trước đó và chấm lại trong môi trường đánh giá hiện tại. Đây không phải bốn lượt train mới đồng thời trong một môi trường đã khóa phiên bản. So sánh chính: checkpoint cuối, 20 lượt seed 2026; kiểm tra bổ sung: 20 lượt seed 2027. Không dùng checkpoint 500k để thay thế checkpoint cuối trong bảng này.

## Kết quả checkpoint cuối

| Cấu hình | Thắng seed 2026 | X trung bình 2026 | Thắng seed 2027 | X trung bình 2027 |
|---|---:|---:|---:|---:|
| Baseline: gamma 0,99; lr 0,00025; entropy 0,01 | 0/20 | 1729,35 | 0/20 | 1673,00 |
| Chỉ giảm gamma xuống 0,9 | 0/20 | 978,00 | 0/20 | 992,30 |
| Chỉ giảm lr xuống 0,0001 | 0/20 | 1111,30 | 0/20 | 1028,20 |
| **Chỉ tăng entropy lên 0,03** | **0/20** | **1958,15** | **2/20** | **2286,85** |

## Kết luận và cấu hình chọn

Chọn **entropy coefficient 0,03** làm cấu hình ứng viên để phát triển tiếp cho 1-2. Trên chỉ số thắng chính thức seed 2026, cả bốn cấu hình vẫn hòa 0/20. Entropy 0,03 có vị trí kết thúc trung bình cao nhất ở cả hai seed và có 2 lượt thắng ở seed bổ sung. Điều này hỗ trợ giả thuyết khám phá mạnh hơn hữu ích, nhưng chưa chứng minh nguyên nhân hay tính ổn định qua nhiều lần train.

Giữ gamma=0,99; lr=0,00025; ent_coef=0,03; gae_lambda=0,95; clip_coef=0,2; update_epochs=4; num_envs=16; num_steps=256; torch_threads=2; total_steps=1000000; anneal_lr=true. File cấu hình tái chạy: `configs/hien_1-2_entropy003.yaml`.

**Chưa đạt màn 1-2.** Không thay bản nộp 1-4 hiện có bằng kết quả này. Đây chỉ là lựa chọn tốt nhất trong đợt thử trên 1-2, không phải cấu hình tốt nhất cho mọi màn. Không dùng trung bình 2/40 để thay giao thức chấm đề 20 lượt seed 2026.

Hai seed đánh giá không phải hai seed huấn luyện. Bước xác nhận tiếp theo nên so baseline và entropy 0,03 ở một seed train mới với cùng ngân sách và cùng môi trường. Chưa tự khởi chạy thêm trong lần chốt kết quả này. Nếu tăng ngân sách khi resume, phải ghi rõ lịch learning rate mới vì lịch cũ đã giảm gần về 0 ở 1M.

Đã cân nhắc đổi thuật toán: giữ PPO vì đề yêu cầu tự cài PPO và các test tương ứng. Reward shaping, cắt lượt không tiến và đổi kiến trúc là các hướng hợp lệ nhưng chưa được thử trong đợt này; không tuyên bố chúng tốt hơn khi chưa có số liệu.

## Dữ liệu và tái tạo

- Kết quả, config thực tế, log, video, checkpoint: `runs/1-2/hien-ablation-20261129/`.
- `summary.json`: toàn bộ kết quả; `manifest.json`: giả thuyết và SHA256 nguồn; `base_commit.txt`: commit code gốc.
- Checkpoint ứng viên: `runs/1-2/hien-ablation-20261129/entropy003/checkpoints/step_001003520.pt`.
- Script hàng đợi: `scripts/thu_nghiem_hien_20261129.py` (cần đặt baseline tại `baseline/step_001003520.pt`; dùng thư mục đầu ra mới nếu chạy lại).
- Đã qua 36/36 test trước train; bản sao dữ liệu Ubuntu và ổ D đã đối chiếu SHA256.

Tái chạy từ model 1-1, không tiếp tục checkpoint 1M:

```bash
python -m mario_ppo.train --config configs/hien_1-2_entropy003.yaml run_dir=runs/1-2/TEN_LUOT_MOI
```