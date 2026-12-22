# Bộ dữ liệu phát triển giao Linh

Bộ này ghép 116 mẫu train Wave 1 với 46 mẫu A11/A33 đã phân tích ở Wave 2. Train có 162 trạng thái của 83 lượt, gồm 27 mẫu dương (C11 có 14, A11 có 8, A33 có 5). Validation giữ đủ 22 trạng thái và 6 mẫu dương của Wave 1. Dữ liệu A11/A33 đã dùng để phân tích lỗi của mô hình cũ, nên khi dùng chúng để train, hiệu quả của mô hình mới cần được đánh giá trên tập độc lập.

Ba tệp dùng trực tiếp với scripts.linh_predictor.load_dataset. Ghép bằng state_id, đặc trưng CNN có 512 chiều. metrics.csv chỉ giữ D cần cho predictor. Mỗi nhãn Wave 1 train dựa trên 5 seed tiếp diễn, còn A11/A33 dùng 10 seed. Dùng cùng ngưỡng D ≥ 0,5. So sánh cũ và mở rộng phản ánh cả sự khác nhau về thành phần checkpoint và số seed dùng để đo nhãn.

Đây là bản ghép của các lượt đã hoàn thành. Kế hoạch thu mới và seed đề xuất nằm trong [bàn giao của Hiền](../../../../docs/hien-bo-sung-du-lieu-4-2.md).
