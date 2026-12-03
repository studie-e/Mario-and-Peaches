# Linh — level 1-4, transfer learning, seed 2

Run được dừng theo quyết định của nhóm tại **9,506,816 bước**. Phiên part 4 hướng tới 10M đã được dừng và notebook Kaggle đã bị xóa; checkpoint trong thư mục này là checkpoint hoàn chỉnh cuối cùng được giữ lại.

## Kết quả

- Level: `1-4`
- Seed: `2`
- Gamma: `0.99`
- Global step: `9,506,816`
- Final evaluation: `20/20` lượt về đích (`flag_rate = 1.0`)

## Artefact

- `checkpoints/step_009506816.pt`: model, optimizer, config và global step để có thể resume.
- `config.yaml`: cấu hình của phiên cuối.
- `progress.csv`: lịch sử train đã nối từ ba phiên Kaggle.
- `evals.csv`: lịch sử eval đã nối từ ba phiên Kaggle.
- `evaluation_20.json`: kết quả đánh giá cuối trên 20 episode.
- `summary.json`: tóm tắt do job Kaggle part 3 sinh ra.
- `training_part3.log`: log của phiên hoàn tất checkpoint cuối.
- `videos/`: video checkpoint cuối và video đánh giá 20 episode; các file MP4 được giữ ở máy và bị Git bỏ qua.

Trong `progress.csv` và `evals.csv`, dữ liệu part 1 sau bước `3,502,080` được loại bỏ vì part 2 nối từ checkpoint `3,502,080`; các bước chạy thêm nhưng chưa được lưu trước khi Kaggle hết giờ không thuộc dòng checkpoint cuối.
