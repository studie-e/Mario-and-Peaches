# Linh — màn ngoài danh sách 7-1, transfer từ 1-1

Phiên Kaggle part 1 được dừng theo yêu cầu của nhóm ở khoảng 2,81 triệu bước. Các checkpoint đã ghi trước khi dừng vẫn tải được. Đây **không phải** lượt 10 triệu bước hoàn chỉnh.

Để so sánh công bằng với các thành viên chỉ train 1 triệu bước, checkpoint được chọn để push là `checkpoints/step_001003520.pt` (mốc PPO đầu tiên sau 1M bước). Các checkpoint khác chỉ lưu local, không đưa lên Git.

- Nguồn transfer: `best_models/1-1/xuat-phat-1-1.pt` của nhóm (trọng số 1-1, reset bước và optimizer).
- Cấu hình: `level=7-1`, `seed=2`, `gamma=0.99`, `num_envs=16`, `num_steps=256`, `torch_threads=2`; lịch LR đặt theo `total_steps=10_000_000`.
- Đánh giá checkpoint 1M: 20 episode, seed 2026, `flag_rate=0.05` (1/20), `mean_x_pos=1630`.
- Kaggle: https://www.kaggle.com/code/dieulinhvuhoang/mario-ppo-linh-7-1-transfer-seed2-10m-part-1

Lệnh chấm lại:

```bash
python -m mario_ppo.evaluate --ckpt runs/7-1/linh/transfer-seed2-part1-cancelled/checkpoints/step_001003520.pt --level 7-1 --episodes 20 --seed 2026 --out ket-qua-7-1-linh-1m.json
```
