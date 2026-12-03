# Linh 1-4 — local teacher evaluation

Checkpoint: `runs/1-4/linh/transfer-seed2-step009506816/checkpoints/step_009506816.pt`

Giao thức chấm công khai của giảng viên:

```bash
python -m mario_ppo.evaluate \
  --ckpt runs/1-4/linh/transfer-seed2-step009506816/checkpoints/step_009506816.pt \
  --level 1-4 --episodes 20 --seed 2026 \
  --out results/linh-1-4-local-eval-20261203/teacher-20.json \
  --video results/linh-1-4-local-eval-20261203/teacher-20.mp4
```

Kết quả chạy local bằng CPU trong Ubuntu WSL:

- Global step: `9,506,816`
- Flag rate: `1.00` (`20/20` lượt về đích)
- Mean x position: `2267.55`
- Khoảng x position: `2267–2268`
- Khoảng số bước tác tử: `191–250`
- Kết quả trùng khớp lần đánh giá 20 lượt đã chạy trên Kaggle ở mọi trường kết quả.

`teacher-20.mp4` được giữ ở máy và bị Git bỏ qua theo quy ước chung của repo.
