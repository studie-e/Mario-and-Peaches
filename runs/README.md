# Kết quả huấn luyện của nhóm

Mỗi lần train được lưu theo cấu trúc:

```text
runs/<màn>/<thành viên>/<tên-run>/
├── config.yaml
├── progress.csv
├── evals.csv
├── checkpoints/step_*.pt
└── videos/step_*.mp4
```

Tên run nên ghi đủ đặc điểm cần phân biệt như phương pháp, seed, số bước hoặc số môi trường. Checkpoint dùng đúng global step với 9 chữ số để có thể sắp xếp theo tên file.

Video bị Git bỏ qua để tránh làm repository quá nặng. Các file cấu hình, CSV, checkpoint chốt và kết quả đánh giá cần được giữ cùng run tương ứng.

## Các run hiện có

- `1-1/`: các run so sánh ban đầu của Chi, Cúc, Hiền và Linh.
- `1-4/linh/transfer-seed2-step009506816/`: run chuyển giao của Linh được chốt để thi đấu.
- `2-1/linh/transfer-seed2-1m/` và `3-1/linh/transfer-seed2-1m/`: hai run chuyển giao dùng khi chọn màn.
