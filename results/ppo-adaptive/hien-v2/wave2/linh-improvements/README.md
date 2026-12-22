# Linh · Thử cải thiện predictor, tách khỏi cặp holdout2

Ngày 22/12/2026. Thí nghiệm phát triển trên 162 trạng thái train (27 nhãn dương) từ Wave 1 + A11/A33 Wave 2. Chia chéo 5 phần theo **lượt chơi gốc**: 83 lượt, không tách hai trạng thái cùng lượt qua train và phần chấm. Validation Wave 1 có 22 trạng thái, 6 nhãn dương; trước đây nó đã tham gia chọn MLP, nên các số ở đây chỉ là kiểm tra bổ sung. Không đọc nhãn test Wave 1 hay holdout2.

| Đầu vào / mô hình | PR-AUC chia theo lượt gốc | PR-AUC validation cũ |
|---|---:|---:|
| MLP gốc, CNN 512 chiều | 0,472 | 0,384 |
| PCA 32 chiều + MLP phân loại | 0,430 | 0,323 |
| PCA 32 + entropy, p0…p6, critic + MLP phân loại | 0,514 | 0,302 |
| Chỉ entropy, p0…p6, critic + MLP phân loại | 0,180 | 0,319 |
| Ridge hồi quy D, PCA 32 + đặc trưng chính sách | 0,253 | 0,243 |
| Huber hồi quy D, cùng đầu vào | 0,190 | 0,424 |
| MLP hồi quy D, cùng đầu vào | 0,245 | 0,582 |
| Đối chứng entropy thấp | 0,281 | 0,417 |

MAE D của Ridge, Huber, MLP hồi quy lần lượt là 0,253/0,244/0,286 trong chia chéo và 0,311/0,265/0,266 trên validation cũ. Spearman D của cả ba ở hai phép kiểm tra gần 0 (−0,090 đến 0,068). Chi tiết đầy đủ trong [report.json](report.json).

**Đánh giá:** PCA đơn lẻ chưa cải thiện. PCA + đặc trưng chính sách tăng PR-AUC chia chéo thêm 0,042 so với MLP 512 chiều, nhưng giảm 0,082 trên validation cũ. Khoảng 95% của chênh lệch PR-AUC khi bootstrap theo lượt gốc là **−0,081 đến 0,163** (2.000 lần rút), bao gồm 0. MLP hồi quy D có PR-AUC 0,582 trên 22 trạng thái validation nhưng chỉ 0,245 trong chia chéo theo lượt; Spearman gần 0. Các tín hiệu trái chiều này chưa đủ để thay mô hình chính hoặc nộp ứng viên phụ vào holdout2. D liên tục không tự giải quyết nhiễu nhãn do Wave 1 dùng 5 seed tiếp diễn còn Wave 2 dùng 10. Một số lượt MLP chạm giới hạn 400 vòng tối ưu trước khi hội tụ; giới hạn được giữ cố định trong phép thử.

**Đề xuất tiếp:** giữ nguyên cặp MLP 512 chiều cho phép so sánh dữ liệu cũ với cũ + mới trên holdout2. Khi dữ liệu thu mới của Hiền đến, fit cặp đúng [giao thức Cúc](../../../../ppo-validation/holdout2/PROTOCOL.md) và khóa dự đoán trước khi mở nhãn. Với hướng cải thiện, ưu tiên tăng lượt gốc độc lập và số checkpoint, rồi định nghĩa phép đánh giá nhãn D và D_cv cùng số seed trước khi thử thêm PCA hoặc hồi quy. Nếu muốn một ứng viên phụ trên holdout2, cần Cúc ghi nhận và khóa dự đoán của ứng viên đó **trước** khi mở nhãn.

Chạy lại bằng `python -m scripts.linh_improvement_experiments --out <thu-muc-moi>`. PCA và chuẩn hóa được fit riêng trong từng phần train, không fit trên phần chấm.
