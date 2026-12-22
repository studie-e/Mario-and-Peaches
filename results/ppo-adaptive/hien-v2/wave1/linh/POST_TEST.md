# Linh · đối chiếu sau khi khóa mô hình

Mô hình MLP, bộ chuẩn hóa và 55 dự đoán Wave 1 đã khóa ở commit `70ae865`; không fit lại hoặc chọn lại bằng test. [Mã kiểm tra](../../../../../scripts/linh_posttest_audit.py) chỉ đọc validation công khai và hai checkpoint A11/A33 mới. [Bảng JSON](post_test_analysis.json) ghi số liệu tính lại. Nhãn test Wave 1 vẫn do Cúc giữ riêng; các số test bên dưới lấy từ [báo cáo của Cúc](../../../../ppo-validation/REPORT.md), không tính lại từ nhãn riêng.

## Kết quả ngoài tập train

| Tập | Trạng thái dương | PR-AUC MLP | PR-AUC entropy thấp |
|---|---:|---:|---:|
| Validation dùng chọn MLP | 6/22 | 0,575 | 0,417 |
| Test mù Wave 1, Cúc mở một lần | 6/55 | 0,29 | 0,38 |
| A11, checkpoint mới | 8/22 | 0,369 | 0,610 |
| A33, checkpoint mới | 5/24 | 0,377 | 0,495 |

Test và hai tập A cho thấy chưa có bằng chứng MLP hơn quy tắc entropy thấp. Mỗi tập có ít trạng thái dương; Cúc và Hiền đều báo khoảng bất định rộng. Điểm validation là điểm đã dùng để chọn mô hình nên không đại diện cho độ chính xác trên dữ liệu mới.

## Điểm u(s) có chỉ đúng cơ hội cải thiện không?

`D` là chênh lệch tỷ lệ thắng giữa nút tốt nhất và tệ nhất. `R` là phần thắng ước tính còn có thể đạt nếu đổi từ chính sách hiện tại sang nút tốt nhất. `R_cv` chọn và chấm trên seed tách biệt hơn; giá trị âm có thể xuất hiện. Mô hình được train theo `D >= 0,5`, không theo `R` hoặc `R_cv`. Các tương quan dưới đây chỉ mô tả dữ liệu đã xem, không phải kiểm định độc lập.

| Tập công khai | Spearman u–D | Spearman u–R_cv | β trung bình nếu dùng u | Số trạng thái có β > 0,01 |
|---|---:|---:|---:|---:|
| Validation, 22 trạng thái | 0,473 | 0,510 | 0,00591 | 3 |
| A11, 22 trạng thái | −0,172 | −0,506 | 0,00899 | 5 |
| A33, 24 trạng thái | −0,046 | −0,086 | 0,00557 | 2 |

Trong validation, cả 6 trạng thái có `D >= 0,5` đều có `R_cv <= 0,0017`: chúng nhạy với hành động, nhưng chính sách đang tránh phần lớn nút tệ. Ở A11, hai trong tám trạng thái dương có `R_cv > 0,01`; ở A33 không có trạng thái dương nào đạt mức đó. Các mốc `0,01` ở đây chỉ để mô tả sau khi xem dữ liệu, không thay ngưỡng nhãn đã khóa.

Trạng thái có `u` cao nhất trên validation là `B11-60003-1`: `u=0,970`, `D=0,1`, `R_cv=0,0143`. Ở A11, trạng thái có `u` cao nhất là `A11-52009-1`: `u=0,999`, `D=0,3`, `R_cv=-0,0793`. Điều này cho thấy dự đoán `D` và chọn nơi tăng entropy để cải thiện PPO là hai câu hỏi khác nhau. Không suy ra tác động nhân quả lên PPO từ những phép đo một bước này.

## Bàn giao cho vòng PPO

- Giữ nguyên MLP đã khóa và công thức β(s) trong [giao thức của Chi](../../../chi-verify-20261222/official-protocol.json). Không dùng test Wave 1 hay A11/A33 để sửa nhánh chính thức đã khóa.
- Khi chấm các nhánh PPO, đối chiếu `learned_beta` với `ppo_original`, `shuffled` và `fixed_mean_train` trên cùng seed train và ngân sách. Bộ đối chứng này đã có trong giao thức; `fixed_mean_train` giúp tách tác động của mức β trung bình thấp hơn 0,01.
- Nếu nhóm muốn thử mô hình mới nhắm vào `R` hoặc `R_cv`, cần giao thức và tập kiểm tra độc lập mới. Các phân tích trong tài liệu này chỉ dùng để đặt giả thuyết.

Chạy lại bảng công khai từ gốc repo: `python -m scripts.linh_posttest_audit`.
