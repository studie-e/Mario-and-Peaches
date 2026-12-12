# nop-bai/: bản nộp cuối (Hiền phụ trách)

Thư mục này chứa các tệp sẽ nộp, ngoài mã nguồn. Mã nguồn được `scripts/dong_goi.py` lấy từ gốc repo.

```
nop-bai/
├── runs/<màn>/<run>/     config.yaml, progress.csv, evals.csv   (đúng lần chạy sinh ra checkpoint nộp)
├── checkpoints/<màn>.pt                                         (checkpoint đã chọn để nộp)
├── danh-gia/ket-qua-<màn>.json, <màn>.mp4                       (sinh bằng lệnh Mục 4)
├── bao-cao.pdf
└── trinh-chieu.pdf (hoặc .pptx)
```

Cách đưa một checkpoint vào đây (chấm đúng lệnh Mục 4, ghi video, chép nhật ký của lần chạy):

```bash
python scripts/cham_diem.py --level 1-1 --nop runs/1-1/<run>/checkpoints/step_003000000.pt
```

Kiểm tra và nén:

```bash
python scripts/dong_goi.py <số-nhóm> --kiem-tra
python scripts/dong_goi.py <số-nhóm>
```

Nếu checkpoint màn thưởng được học chuyển giao từ checkpoint 1-1, ghi rõ trong báo cáo checkpoint xuất phát
(`scripts/chuyen_giao.py` lưu đường dẫn nguồn trong khóa `nguon` của tệp .pt).

## Bộ nộp cập nhật ngày 12/12/2026

Ba checkpoint `1-1.pt`, `1-4.pt`, `2-4.pt` đã được chấm lại 20 lượt với seed 2026, mỗi bản thắng 20/20. JSON và video tương ứng nằm trong `danh-gia/`. `model_manifest.json` ghi nguồn và SHA-256 của từng tệp.

`runs/2-4/hien-transfer-resume-3m/` chứa log gộp theo lịch sử checkpoint thực sự dùng. `resume_history.json` giải thích mốc 1M, lần tăng lịch learning rate lên 3M và lần khôi phục ở 1.503.232 bước. Cấu hình từng đoạn được giữ trong `source_segments/`.

`bao-cao.pdf` có 8 trang. Kết quả kiểm tra mã nguồn và đối chiếu model/video nằm trong `validation/`. Dựng lại hình bằng `scripts/ve_hinh_bao_cao.py` trong môi trường train; dựng PDF bằng `scripts/build_report_hien.py` với ReportLab 4.4.4 và font DejaVu của Ubuntu.

Trước khi tạo ZIP cuối, cần bổ sung `trinh-chieu.pdf` hoặc `trinh-chieu.pptx` từ Linh và thay `<số-nhóm>` bằng số nhóm thật trong lệnh đóng gói.
