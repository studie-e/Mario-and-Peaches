# Kaggle jobs

Mã chạy Kaggle được xếp theo `kaggle_jobs/<thành viên>/<màn>/`.

- `linh/1-1/gamma09-seed2-3m/`: launcher cho run 3M ban đầu.
- `linh/1-4/training/part-1..3/`: ba phiên nối tiếp của run chuyển giao màn 1-4.
- `linh/1-4/datasets/`: metadata của các dataset checkpoint dùng để nối phiên.
- `linh/2-1/` và `linh/3-1/`: launcher của hai run dùng khi chọn màn.
- `linh/7-1/transfer-seed2-10m/`: màn ngoài danh sách của Linh, học chuyển giao từ checkpoint 1-1 tốt nhất; phiên đầu dừng ở 3,002,368/10M bước để nối tiếp an toàn trên Kaggle.

Checkpoint và thư mục tải thô trong cây này bị Git bỏ qua vì là bản trung gian hoặc bản sao. Artefact chốt để đánh giá và so sánh nằm trong `runs/`.
