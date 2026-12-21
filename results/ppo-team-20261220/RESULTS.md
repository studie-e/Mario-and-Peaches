# Kết quả thí nghiệm PPO của nhóm 10

Đã chấm đủ 9/9 mô hình 4-2 và 8/8 mô hình 1-1. Mỗi mô hình có 20 lượt cho mỗi seed 2026, 123 và 731. Bảng chỉ ghi các lượt đã chấm đủ.

## 4-2 · Ảnh hưởng của thưởng tiến độ

| Model | Cờ /60 | Thắng đầu | Lượt warp | Tỷ lệ lượt | Tỷ lệ bước | Cắt kẹt | Tới 2.700 | Cuối warp /60 | Cuối <2.700 | Cuối 2.866 ±32 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4-2-A-s11 | 42 | 305264 | 9 | 0.0020 | 0.0014 | 0.0173 | 0.2744 | 0 | 9 | 9 |
| 4-2-B-s11 | 1 | 219376 | 839 | 0.2041 | 0.1294 | 0.2233 | 0.2970 | 55 | 2 | 2 |
| 4-2-C-s11 | 58 | 234528 | 1 | 0.0002 | 0.0002 | 0.0244 | 0.3831 | 0 | 1 | 1 |
| 4-2-B-s22 | 56 | 274208 | 1 | 0.0002 | 0.0002 | 0.0286 | 0.3962 | 0 | 3 | 1 |
| 4-2-C-s22 | 54 | 289216 | 1 | 0.0002 | 0.0002 | 0.0465 | 0.3875 | 0 | 0 | 3 |
| 4-2-A-s22 | 0 | 408528 | 426 | 0.0948 | 0.0660 | 0.1085 | 0.2218 | 38 | 11 | 11 |
| 4-2-C-s33 | 0 | 314624 | 1222 | 0.3063 | 0.1890 | 0.3159 | 0.3342 | 59 | 1 | 0 |
| 4-2-A-s33 | 48 | 308192 | 2 | 0.0005 | 0.0003 | 0.0522 | 0.3897 | 0 | 3 | 8 |
| 4-2-B-s33 | 40 | 230880 | 1 | 0.0002 | 0.0002 | 0.0249 | 0.3443 | 0 | 10 | 8 |

![So sánh theo seed](seeds.png)

Thắng đầu tính bằng bước train. Lượt warp tính khi có ít nhất một bước trong dải. Tỷ lệ theo lượt dùng lượt train đã xong. Tỷ lệ theo bước tính cả lượt dở. Ba cột cuối chỉ xét x khi chấm, không suy nguyên nhân chết từ x.

| Seed | Cặp | Δ cờ | Δ tỷ lệ cờ | Δ lượt warp | Δ bước warp | Δ cắt kẹt | Δ cuối warp |
|---|---|---|---|---|---|---|---|
| 11 | B-A | -41 | -0.6833 | 0.2020 | 0.1280 | 0.2060 | 55 |
| 11 | C-B | 57 | 0.9500 | -0.2039 | -0.1293 | -0.1989 | -55 |
| 22 | B-A | 56 | 0.9333 | -0.0945 | -0.0659 | -0.0799 | -38 |
| 22 | C-B | -2 | -0.0333 | 0.0000 | 0.0000 | 0.0179 | 0 |
| 33 | B-A | -8 | -0.1333 | -0.0002 | -0.0001 | -0.0273 | 0 |
| 33 | C-B | -40 | -0.6667 | 0.3061 | 0.1889 | 0.2910 | 59 |

### Kết luận theo từng đối chứng

- B-A có số lượt thắng chưa cùng tăng hoặc cùng giảm ở cả ba seed. Chênh lệch theo seed 11, 22, 33 là [-41, 56, -8] trên 60 lượt. Chênh lệch tỷ lệ lượt vào warp trung bình là +3.58 điểm phần trăm.
- C-B có số lượt thắng chưa cùng tăng hoặc cùng giảm ở cả ba seed. Chênh lệch theo seed 11, 22, 33 là [57, -2, -40] trên 60 lượt. Chênh lệch tỷ lệ lượt vào warp trung bình là +3.41 điểm phần trăm.

Nếu ít lượt tới x ≥ 2.700 thì khó tách lựa chọn hai đường. Ba seed train là ba lần học độc lập. Mọi nhóm đều có thưởng x cơ sở.

## 1-1 · Tách hai hệ số chiết khấu

| Seed | γ GAE | γ chuẩn hóa | AUC | Mốc 0,8 | Cờ /60 | SD thô | SD chuẩn hóa |
|---|---|---|---|---|---|---|---|
| 11 | 0.9000 | 0.9000 | 0.2965 | 946176 | 52 | 0.1770 | 0.1263 |
| 11 | 0.9000 | 0.9900 | 0.2345 | Chưa đạt trong 1M | 30 | 0.1878 | 0.0261 |
| 11 | 0.9900 | 0.9000 | 0.0298 | Chưa đạt trong 1M | 4 | 0.2070 | 0.1545 |
| 11 | 0.9900 | 0.9900 | 0.1628 | Chưa đạt trong 1M | 29 | 0.1928 | 0.0288 |
| 22 | 0.9000 | 0.9000 | 0.3833 | 888832 | 55 | 0.1695 | 0.1229 |
| 22 | 0.9000 | 0.9900 | 0.1899 | Chưa đạt trong 1M | 31 | 0.1892 | 0.0272 |
| 22 | 0.9900 | 0.9000 | 0.0135 | Chưa đạt trong 1M | 6 | 0.2134 | 0.1606 |
| 22 | 0.9900 | 0.9900 | 0.0918 | Chưa đạt trong 1M | 16 | 0.1932 | 0.0300 |

AUC chia tổng bước, dùng tỷ lệ thắng 100 lượt gần nhất ở cuối mỗi rollout. Mốc 0,8 lấy từ cùng chuỗi train. SD là trung bình độ lệch chuẩn mỗi rollout.

| Seed | Tăng 0,90 → 0,99 | γ còn lại | Δ AUC | Δ cờ /60 |
|---|---|---|---|---|
| 11 | norm_gamma | 0.9000 | -0.0620 | -22 |
| 11 | gae_gamma | 0.9000 | -0.2667 | -48 |
| 11 | gae_gamma | 0.9900 | -0.0718 | -1 |
| 11 | norm_gamma | 0.9900 | 0.1330 | 25 |
| 22 | norm_gamma | 0.9000 | -0.1934 | -24 |
| 22 | gae_gamma | 0.9000 | -0.3698 | -49 |
| 22 | gae_gamma | 0.9900 | -0.0982 | -15 |
| 22 | norm_gamma | 0.9900 | 0.0782 | 10 |
