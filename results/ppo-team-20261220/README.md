# Nhóm 10 · Thực nghiệm PPO ngày 20/12/2026

**[Mở demo so sánh hai đường đi](demo.html)** · [Kết quả train dài và chấm chính thức](RESULTS.md) · [Cấu hình 17 lượt](protocol.json) · [Dữ liệu phát lại gốc](../hien-4-2-replay-20261220/README.md)

Hoàn tất ngày 21/12/2026 với 17 mô hình, 17.059.840 bước train và 1.020 lượt chấm. Xem [biên bản kiểm tra](REVIEW-RESULT.md). Mỗi ô theo seed train dưới đây gộp 20 lượt cho từng seed đánh giá 2026, 123 và 731. Các seed đánh giá dùng chung giữa các mô hình.

## 4-2 · Giới hạn thưởng tiến độ có ngăn Mario đi nhầm vào warp?

| Thưởng thêm khi lập kỷ lục x | Seed 11 | Seed 22 | Seed 33 | Tổng |
|---|---:|---:|---:|---:|
| A · Không cộng thêm | 42/60 | 0/60 | 48/60 | 90/180 (50,0%) |
| B · 0,01 mỗi pixel | 1/60 | 56/60 | 40/60 | 97/180 (53,9%) |
| C · Như B, dừng cộng tại x = 3.161 | 58/60 | 54/60 | 0/60 | 112/180 (62,2%) |

**C dẫn đầu về tổng số cờ nhưng vẫn có thể học sai đường.** Trên seed 11, chuyển từ B sang C giảm số lượt kết thúc trong dải warp từ 55 xuống 0 và tăng 57 cờ. Trên seed 33, cùng thay đổi này làm số lượt kết thúc trong dải tăng từ 0 lên 59 và mất 40 cờ. Cả ba nhánh vẫn có thưởng x cơ sở. Chỉ chặn phần cộng thêm sau đích chưa đủ để ngăn hành vi này.

Ba checkpoint ít cờ nhất (A22, B11 và C33) đều từng thắng khi train. Khi chấm, chúng chỉ lấy **1/180 cờ** và có **152/180** lượt kết thúc ở x từ 3.518 tới 3.569. Sáu checkpoint còn lại lấy **298/360 cờ**, không lượt nào kết thúc trong dải. Đây là nhóm chọn sau khi xem kết quả. Tọa độ gợi ý vị trí cần xem lại video, chưa chứng minh nguyên nhân của từng thất bại. Xem [thống kê](summary-42.csv) và [chênh lệch theo seed](paired.csv).

Nếu cần demo, chọn [C seed 11](4-2-C-s11/checkpoints/step_001003520.pt) với 19/20, 20/20 và 19/20 cờ. Giữ C seed 33 để trình bày phản ví dụ. Chỉ có ba lần train mỗi cấu hình, nên chưa thể kết luận C ổn định hơn. Lần tiếp theo nên chốt trước các seed train mới và ghi lại lựa chọn tại chỗ rẽ, kể cả những lượt kết thúc sớm.

## 1-1 · Hai hệ số γ tương tác với nhau

| γ GAE | γ chuẩn hóa | Seed 11 | Seed 22 | Tổng |
|---:|---:|---:|---:|---:|
| 0,90 | 0,90 | 52/60 | 55/60 | 107/120 (89,2%) |
| 0,90 | 0,99 | 30/60 | 31/60 | 61/120 (50,8%) |
| 0,99 | 0,90 | 4/60 | 6/60 | 10/120 (8,3%) |
| 0,99 | 0,99 | 29/60 | 16/60 | 45/120 (37,5%) |

**Khi tăng γ chuẩn hóa, chiều thay đổi phụ thuộc vào γ GAE.** Giữ γ GAE ở 0,90 thì mất 22 và 24 cờ. Giữ ở 0,99 thì tăng 25 và 10 cờ. [AUC trên đường học](gamma-pairs.csv) đổi cùng chiều trong cả bốn cặp. Tăng γ chuẩn hóa cũng làm độ lệch chuẩn thưởng sau chuẩn hóa giảm mạnh ở cả hai hàng. Điều này gợi ý cần theo dõi thang thưởng khi thay đổi chân trời chiết khấu.

Trong ngân sách này, ưu tiên **0,90 cho cả hai hệ số**. Chỉ cặp này đạt mốc 80% trong cửa sổ train, ở bước 946.176 và 888.832. Hai seed train chưa đủ để ngoại suy sang màn khác hay ngân sách 3M. [Bảng gốc](summary-gamma.csv) tách điểm chấm cuối khỏi số đo trong train.

## Hiền · Cùng seed vẫn có thể khác dữ liệu

Có hai nguồn ngẫu nhiên cần kiểm tra độc lập.

1. **Đánh giá giữa train** đặt lại seed của Torch. Ở phép thử 64 bước, 12/12 tensor từng bị lệch. Sau khi bọc khối đánh giá bằng `torch.random.fork_rng()`, cả 12 tensor đều khớp. Xem [test hồi quy](../../tests/test_pipeline.py).
2. **Tự reset** của MO Mario tạo lại `np_random` khi không truyền seed. Trước khi sửa, 16 môi trường khớp lượt đầu nhưng A và C có lần lượt 136 và 133 lượt kết thúc trong cùng 4.096 bước đầu. Mạng vẫn chưa cập nhật trong khoảng này. Đây là dấu hiệu phép so sánh đã lẫn nhiễu từ điểm xuất phát.

Khi `env.seeded_noops=true`, mỗi môi trường giữ một bộ sinh riêng khởi tạo bằng seed train cộng chỉ số môi trường. Khởi tạo lại khi truyền seed rõ ràng. Lần tự reset kế tiếp tiếp tục chuỗi cũ. Tùy chọn này chỉ bật khi train các thí nghiệm mới. Bộ chấm gốc tự tạo chuỗi NOOP theo seed đánh giá.

**Kiểm tra sau sửa** dùng lần chạy A 1M và [lần thử C 8.192 bước](smoke-C/config.yaml). [132/132 lượt trong rollout đầu](first-rollout.csv) khớp môi trường, số thứ tự, NOOP, độ dài, bước kết thúc, x cuối và trạng thái. Thưởng có thể khác ngay từ bước đầu. Khi đã cập nhật mạng, các quỹ đạo có thể khác nhau như dự kiến. Lần thử C đã ghi 260 lượt, chưa chạm trần x nên cần kiểm tra trần bằng đường đi cũ. Mọi lượt train dài được kiểm tra lại chuỗi NOOP trước khi chấm.

## Chi · Tách thưởng theo từng thành phần

[Hai video](demo.html) dùng hai chuỗi hành động của checkpoint Chi 4-2 tại 1.003.520 bước. Lượt 2 đi tới warp, lượt 21 lấy cờ. 100 lượt phát lại khớp dữ liệu gốc về NOOP, độ dài, x cuối và tổng 6 lần thắng. Trong 127.592 bước, 91.523 bước thực sự nằm trong dải x 3.518–3.569, chiếm **71,7%**. Con số 87,3% tính cả hành trình của 56 lượt kết thúc ở đó.

| Đường và luật | Cơ sở | Kỷ lục x | Cờ | Kẹt | Tổng | G từ 2.700 |
|---|---:|---:|---:|---:|---:|---:|
| Warp A | 114,33 | 0 | 0 | −6,00 | 108,33 | 18,14 |
| Warp B | 114,33 | 35,27 | 0 | −6,00 | 143,60 | 24,07 |
| Warp C | 114,33 | 31,21 | 0 | −6,00 | 139,54 | 21,97 |
| Cờ A | 105,77 | 0 | 10 | −3,05 | 112,72 | 12,33 |
| Cờ B và C | 105,77 | 31,21 | 10 | −3,05 | 143,93 | 15,44 |

[Đối chiếu từng bước](decomposition.csv) qua `CastleRewardShaping` và `ScalarizeReward` thật trên vector đã lưu. Chênh lệch với phép tính độc lập dưới 0,0001. C giới hạn số pixel nhận thêm thưởng tới 3.161, giữ kỷ lục x thật để xét kẹt. Tiến từ 3.159 đến 3.165 nhận 0,02, đi lùi rồi trở lại nhận 0. Ở lượt warp, C bớt 406 × 0,01 = **4,06** điểm so với B. Lượt lấy cờ giữ nguyên. [Test biên](../../tests/test_chi_reward_shaping.py) kiểm tra cả bước nhảy trên 64 pixel, cờ sau khi qua trần và cắt đúng 150 bước.

## Cúc · Đối chứng và giới hạn suy luận

![Thưởng trước chuẩn hóa](../hien-4-2-replay-20261220/rewards.png)

Với A, chỉ xét đoạn từ lần đầu x ≥ 2.700, đường cờ dẫn 25,25 so với 21,47 nếu cộng thẳng. Khi dùng γ = 0,99, thứ tự đảo thành 12,33 so với 18,14. Riêng +10 khi lấy cờ đến sau 143 bước, đóng góp khoảng **2,38** tại mốc so sánh. C giảm phần thưởng đến sớm trên đường warp nhưng chưa đảo thứ tự trên hai mẫu.

G ở đây là tổng chiết khấu trước chuẩn hóa. Khi train, GAE còn dùng thưởng sau chuẩn hóa và dự báo của critic. [Test GAE](../../tests/test_gae.py) kiểm tra ví dụ khi bị cắt, thưởng 1, γ = 0,5 và V cuối bằng 5 cho mục tiêu 3,5. Nếu kết thúc thật thì không cộng dự báo này. Không để thưởng 10 của lượt mới lan ngược qua biên. Trong [train.py](../../mario_ppo/train.py), ảnh cuối của lượt bị cắt lấy từ `final_obs`.

- **4-2** so B−A và C−B trên từng seed 11, 22, 33. Dự đoán nếu bonus vượt đích tạo động lực vào warp thì C giảm tỷ lệ vào warp so với B. Nếu giảm warp mà cờ đứng yên, kiểm tra tỷ lệ tới mốc 2.700, số lượt kết thúc sớm và cụm x = 2.866 ± 32. Tọa độ chỉ giúp định vị. Nếu các cặp đổi dấu, báo cáo đủ thay vì chọn một seed thuận lợi.
- **1-1** train từ đầu 2 × 2 với γ GAE và γ chuẩn hóa độc lập, mỗi hệ số bằng 0,90 hoặc 0,99, seed 11 và 22. Báo cáo tự tính AUC chia tổng bước của đường thắng train, mốc đầu đạt 0,8, độ lệch chuẩn thưởng trung bình qua các rollout và thắng cuối. Các cặp giữ nguyên một γ khi thay γ còn lại.

## Linh · Chính sách nhìn thấy gì?

![Phân phối hành động tại chỗ rẽ](actions.png)

Ở mốc 2.866, đường trên có xác suất chọn phải + A + B là **94,65%**. Ở đường dưới, xác suất chọn phải + A là **88,49%**. Entropy tương ứng là 0,247 và 0,416 nat. Đây là hành động tiếp theo sau khi vượt mốc, khi hai trạng thái đã khác nhau. [CSV](actions-reference.csv) lưu cả bảy tổ hợp, tổng xác suất mỗi nút và dự báo critic. Mỗi model mới được đo trên đúng [sáu bộ ảnh](observations.npz) này. Các nút có thể cùng xuất hiện nên tổng xác suất các nút riêng có thể vượt 1.

![Độ nhạy với thứ tự ảnh](motion.png)

[Chi và Linh cùng thắng 100/100 ở 1-4](../so-sanh-1-4-bon-nguoi-100-luot-20261204/selection.json). Lấy cùng một lượt của Chi, seed 2026, sau ít nhất hai bước đi ngang cùng độ cao. Chọn 9 thời điểm ngay trước khi bấm A và tăng độ cao ít nhất 10 pixel, cùng 13 thời điểm tiếp tục chạy thẳng không bấm A. So sánh ảnh [0,1,2,3], [3,3,3,3] và [2,1,0,3] khi giữ nguyên mạng.

Khi lặp ảnh cuối ở đoạn chạy thẳng, P(A) trung bình của Chi đổi từ 1,3% lên 55,6%, Linh từ 22,7% xuống 15,3%. Trước cú nhảy, mức thay đổi tuyệt đối trung bình của critic là 0,493 ở Chi và 0,627 ở Linh. Xem [từng thời điểm](motion.csv) và [bảng tổng hợp](motion-summary.csv). Mẫu lấy từ một lượt của Chi nên có thể thiên về hành vi của Chi. Ảnh bị biến đổi có thể khác dữ liệu train. Kết quả đo độ nhạy trên các ảnh này, chưa đo tỷ lệ thắng khi mất lịch sử.

## Kịch bản bảo vệ

1. **Hiền, 1 phút** hỏi lớp liệu chỉ đổi số lượt đánh giá có thay đổi trọng số hay không. Mở [bảng 32 và 64 bước](../../ke-hoach-thuc-nghiem-ppo.md), chỉ vị trí đặt seed và giải thích vì sao còn cần kiểm tra qua nhiều lần reset.
2. **Chi và Cúc, 2 phút** mở `demo.html` cùng thư mục với hai MP4. Dừng tại 2.866, cho lớp đoán đường nào thắng. Tới cuối, chuyển B sang C và chỉ ra 4,06 điểm biến mất ở đường warp. Chuyển sang A để thấy tín hiệu chiết khấu vẫn có thể nghiêng về warp. Lượt 2 dừng ở bước 510 theo luật train, trong khi lượt đánh giá gốc dài 2.000 bước.
3. **Linh, 1 phút** đưa biểu đồ 1-4, hỏi liệu hai mạng cùng điểm có dùng lịch sử giống nhau. Trình bày cách chọn ảnh và giới hạn mẫu. Cuối cùng mở [bảng kết quả](RESULTS.md), kiểm tra dấu chênh lệch theo từng seed. Chỉ trình bày kết quả thực sự đã có.

## Kiểm tra bản tải từ GitHub

Chạy từ gốc repo trong Ubuntu đã cài các phụ thuộc của dự án, pytest và Matplotlib. Mở `demo.html` bằng trình duyệt sau khi tải cả thư mục để hai MP4 nằm cạnh tệp HTML.

```bash
python -m scripts.ppo_review --published
python -m pytest -q tests
```

- Thêm `--replay` vào lệnh đầu để phát lại 20 lượt seed 2026 cho A11 và 1-1 g90/n90 seed 11, cùng lượt đầu của 15 checkpoint còn lại. Muốn chấm riêng C11, dùng `python -m mario_ppo.evaluate --level 4-2 --ckpt results/ppo-team-20261220/4-2-C-s11/checkpoints/step_001003520.pt --seed 2026 --episodes 20`.
- Git lưu 17 checkpoint cuối, 51 JSON đánh giá, cấu hình và dữ liệu phân tích. Máy train giữ thêm 17 checkpoint trung gian, bản mã đóng băng, `start.pt` và log. Chế độ mặc định của [bộ kiểm tra](../../scripts/ppo_review.py) dùng đầy đủ các tệp này. Chế độ `--published` đối chiếu mã trong repo với SHA-256 đã khóa, cho phép khác LF/CRLF ở mã Python và YAML. Tệp nhị phân phải khớp từng byte.
- 14 lượt train trên Kaggle có `kaggle-run.json`, 3 lượt trên WSL. Cả 17 mô hình dùng CPU, 16 môi trường, 2 luồng Torch, 256 bước mỗi môi trường, 245 rollout. Kiến trúc CPU và sai số số học giữa máy có thể ảnh hưởng đường học. Toàn bộ khâu chấm cuối dùng cùng bộ chấm trên WSL. Không cần quyền truy cập các notebook để đọc hay kiểm tra kết quả.
- [Giao thức](protocol.json) ghi nguồn 1-4 và hash của mã, cấu hình, ảnh. Đường dẫn `../` trong cấu hình và JSON được tính từ thư mục làm việc `frozen/` của hàng đợi. Dùng `python -m scripts.ppo_suite --root results/ppo-new-run` cho một đợt mới, giữ nguyên thư mục kết quả hiện tại. Để dựng lại demo từ hai trace, dùng `python -m scripts.ppo_demo` trong một bản sao riêng.
