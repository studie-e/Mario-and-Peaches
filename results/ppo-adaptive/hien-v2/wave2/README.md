# Màn 4-2 · Kiểm tra vai trò của checkpoint và β(s)

Vòng thăm dò dựa trên commit `70ae865`. Không chấm lại test mù Wave 1, không chọn lại mô hình của Linh bằng dữ liệu mới. Bản MLP và các dự đoán đã khóa vẫn nằm trong [thư mục Linh](../wave1/linh/README.md).

## Quyết định sau pilot

**Cùng 9 checkpoint, thứ hạng giữa β(s) và β cố định đảo ở cả ba seed train khi thay cách lấy mẫu ở validation.** Dùng bộ chấm gốc, β(s) kém 13,3 điểm phần trăm. Đặt lại seed đầu mỗi lượt, β(s) hơn 11,7 điểm. Cả hai phép đo đều dùng 20 lượt mỗi checkpoint và cùng thứ tự NOOP. Chưa chọn được cấu hình thắng ổn định. Giữ β cố định 0,01 làm mốc so sánh và giữ nguyên mô hình nộp.

### Kết quả chính theo bộ chấm gốc

| Seed train | β = 0,01 | β(s) | β xáo |
|---|---:|---:|---:|
| 711 | 7/20 | 5/20 | 6/20 |
| 712 | 8/20 | 7/20 | 7/20 |
| 713 | 12/20 | 7/20 | 4/20 |
| Trung bình | 45,0% | 31,7% | 28,3% |

So theo cặp, β(s) thấp hơn β cố định 13,3 điểm phần trăm và cao hơn β xáo 3,3 điểm phần trăm. Chênh lệch với β xáo chủ yếu do seed 713. Chỉ có ba cặp, cùng checkpoint khởi đầu và cùng một seed validation. Không thể kết luận PPO thích ứng luôn thua, cũng không thể quy kết cho một thành viên.

Xem [đối chiếu từng lượt](results/README.md), [chỉ số huấn luyện](results/pilot.csv) và [mã băm script đã gửi](jobs.json). Tổng chi phí là 73.728 bước train và 76.002 bước validation gồm NOOP. Mỗi nhánh có cùng 24.576 bước train qua ba seed. Tổng số bước bao gồm validation không bằng nhau vì các lượt kết thúc ở thời điểm khác nhau.

β trung bình khi chạy PPO là 0,006875 cho nhánh thích ứng và 0,006895 cho nhánh xáo, đều thấp hơn 0,01 khoảng 31%. Đây là một yếu tố có thể ảnh hưởng kết quả. Lượt chính thức vẫn do Cúc chấm trên seed giữ riêng. Đề xuất tiếp theo là so với cấu hình β và learning rate mà Cúc chọn, đồng thời thêm đối chứng β hằng gần mức trung bình thực tế của β(s) để tách ảnh hưởng của cường độ entropy.

### Vì sao cần thận trọng với seed 713?

Các tệp `updates.json` [của seed 713](results/evidence/713) cho thấy cả ba nhánh có mã băm tensor ảnh trùng nhau ở 8/8 đợt train, dù mã băm hành động khác ở một số đợt. Ở validation, β(s) và β xáo có x cuối trùng nhau trong 15 lượt đầu, sau đó mới tách. Kết quả cuối của ba nhánh là 12, 7 và 4 cờ.

Trong `run_episodes`, bộ chấm đặt seed của Torch một lần trước vòng lặp. Thứ tự NOOP và seed reset môi trường khớp nhưng khi độ dài lượt thay đổi, vị trí lấy mẫu ngẫu nhiên ở lượt tiếp theo có thể lệch. Không coi 20 lượt là 20 cặp độc lập có chung toàn bộ số ngẫu nhiên. Không quy toàn bộ độ chênh cho chất lượng predictor.

### Kiểm tra bổ sung sau khi xem kết quả

Giữ nguyên trọng số của cả 9 checkpoint, môi trường, 20 giá trị NOOP, giới hạn bước và chính sách lấy mẫu. Phép kiểm tra đặt lại seed Torch bằng 8102 + i khi reset môi trường ở lượt i, bắt đầu từ i = 0. Nhờ đó số bước của lượt trước không quyết định vị trí lấy mẫu trong lượt sau. Đã kiểm tra x cuối và số bước của lượt đầu trùng với kết quả gốc ở cả 9 checkpoint.

| Seed train | β = 0,01 | β(s) | β xáo | Chỉ β(s) thắng so với cố định | Chỉ cố định thắng |
|---|---:|---:|---:|---:|---:|
| 711 | 5/20 | 9/20 | 5/20 | 6 | 2 |
| 712 | 7/20 | 9/20 | 8/20 | 3 | 1 |
| 713 | 9/20 | 10/20 | 10/20 | 1 | 0 |
| Trung bình | 35,0% | 46,7% | 38,3% | — | — |

Ở seed 713, β(s) và β xáo nay trùng kết quả thắng/thua 20/20 lượt, trùng cả số bước và x cuối ở 19/20 lượt. Với β cố định, chỉ một lượt khác kết quả thắng/thua. Chênh lệch lớn ban đầu ở seed này không lặp lại.

Phép đo thứ hai thay cả chuỗi ngẫu nhiên sau lượt đầu. Kết quả cho thấy **độ nhạy với lấy mẫu**, chưa xác định phần chênh lệch do cách đặt seed và phần do tình cờ gặp chuỗi dễ hơn. Cả hai đều là validation trên cùng trọng số. Không gộp hai bảng, không thay bộ chấm gốc, không chọn cách cho điểm cao hơn. Tổng cộng 73.728 bước train và 148.259 bước validation, trong đó 72.257 bước để kiểm tra bổ sung.

Xem [số lượt thắng](results/resets.csv), [từng lượt cùng mã băm checkpoint](results/evidence/paired_validation.json) và [mã kiểm tra](../../../../scripts/hien_paired_validation.py). Cúc nên khóa trước cách chấm và dùng nhiều seed giữ riêng cho cả ba nhánh. Báo chênh lệch theo từng seed train và độ biến động giữa seed, không đếm 60 lượt như 60 lần train.

## Mô hình đã học tín hiệu gì?

| Cách xếp hạng | AP trên 22 mẫu validation | AP riêng 8 mẫu C11 | Tỷ lệ dương trong top 4 toàn tập |
|---|---:|---:|---:|
| Điểm hằng | 0,273 | 0,750 | 27,3% theo kỳ vọng |
| Chỉ dùng checkpoint | **0,750** | 0,750 | 3/4 theo kỳ vọng |
| MLP đã khóa | 0,575 | 0,931 | 3/4 |
| Logistic chọn trong train | 0,565 | 0,931 | 2/4 |

AP là average precision, cùng cách tính PR-AUC với Linh. Khi hòa điểm ở ngưỡng top 4, chỉ số tính theo kỳ vọng. Xem [bảng gốc](validation.csv).

Đối chứng theo checkpoint gán cho mỗi trạng thái tỷ lệ dương của checkpoint đó **trong train**. B11 đạt 0/37, C11 đạt 14/39, C33 đạt 0/40. Sang validation, cả sáu trạng thái dương đều nằm trong tám mẫu C11. Đối chứng này đặt cả tám lên đầu. Nó không sử dụng ảnh và chỉ có tác dụng chẩn đoán vì không có tỷ lệ đã biết cho checkpoint mới.

MLP xếp bốn mẫu dương lên đầu khi chỉ xét C11. Tuy nhiên, trong 28 cách đặt sáu nhãn dương vào tám vị trí, có năm cách cho AP ít nhất bằng con số quan sát. Đây là mô tả độ nhạy, không phải kiểm định độc lập vì có trạng thái cùng lượt và chính tập này từng được dùng để chọn MLP. Không thể kết luận mạng chỉ nhận ra checkpoint hoặc đã học được quy luật tổng quát.

## Khi nào đáng khám phá thêm?

Trong [22 trạng thái validation](opportunity.csv), chỉ 3 trạng thái được gán β cao hơn 0,01 theo công thức mới. Hai trong số đó có nhãn quan trọng. Điểm u cao nhất thuộc B11-60003-1, nơi D chỉ bằng 0,1. Vì thế xếp hạng bằng AP và chọn độ lớn β là hai câu hỏi riêng.

D đo cách biệt giữa nút tốt nhất và tệ nhất. R đo phần có thể cải thiện khi đổi từ phân bố hành động hiện tại sang nút tốt nhất, theo tỷ lệ lấy cờ quan sát được. **Cả 6 trường hợp D ≥ 0,5 đều có R và R_cv dưới 0,0017**, tức lợi ích ước tính dưới 0,17 điểm phần trăm. Mạng đã tránh được phần lớn hành động tệ ngay ở những nơi hậu quả chọn sai lớn nhất.

Ví dụ C11-60004-2 có ba nút thắng 10/10, bốn nút còn lại thắng 0/10. D bằng 1, nhưng tỷ lệ thắng tính theo xác suất chọn nút của mạng là 99,966%. Nếu tăng xác suất các nút tệ, kết quả có thể giảm. Cần phân biệt nguy cơ chọn sai với dư địa cải thiện.

Đây là phân tích sau khi xem validation, chỉ có 10 seed mỗi nút. R ước lượng từ can thiệp một bước, không đo tác động của thay đổi entropy lên quá trình học. Chính sách sinh 6 mẫu là C11 ở 1.003.520 bước, còn pilot PPO bắt đầu tại 503.808 bước. Không thể dùng 6 mẫu này để quy nguyên nhân cho kết quả PPO. Vòng tiếp có thể so một mô hình dự đoán R_cv hoặc thử đảo chiều tác động của u, với cùng ngân sách và đối chứng xáo. Không thay mô hình đã khóa.

## Thử giảm chiều

Dùng 4 phần trong train, chia nhóm theo lượt gốc với seed 17. Khớp lại StandardScaler, PCA và Logistic Regression trong từng phần. Thử 512 chiều gốc hoặc PCA còn 8, 16, 32 chiều, kết hợp C bằng 0,001, 0,01, 0,1 và 1. Xếp theo AP gộp dự đoán ngoài phần học. Dùng validation để mô tả, không chọn lại.

- Cấu hình được chọn vẫn dùng 512 chiều và C = 1. AP trên train là 1,000, ngoài phần học 0,218 và validation 0,565.
- Trong các cấu hình PCA, AP validation cao nhất 0,541 ở 32 chiều và C = 0,1. Cấu hình này không được chọn. [Cả 16 cấu hình](pca.csv).
- [Bỏ từng checkpoint](holdout.csv) cho thấy nếu bỏ C11 thì train mất toàn bộ nhãn dương. Nếu giữ riêng B11 hoặc C33 thì tập chấm tương ứng không có dương. Không gán điểm 0 cho những phép so sánh thiếu lớp.

## Đánh giá trên checkpoint mới

Giữ MLP cố định. Chọn A11 và A33 dựa trên điểm qua màn đã có là 42/60 và 48/60, không xem nhãn nhánh trước khi chọn. Hai phiên sử dụng bước 1.003.520. A11 có seed gốc 52000–52011, A33 có 52012–52023. Mỗi lượt dùng hai mốc rút đều trong 400–1.700 và 1.700–2.900 bằng `default_rng([seed,2])`. Không tới thì bỏ, không lấy lượt thay thế. Mỗi mốc dùng 10 seed tiếp diễn 4601–4610 × 7 nút, tối đa 3.360 nhánh cộng 48 đối chứng. Tách hoàn toàn khỏi 100 lượt gốc và B33.

Loại ảnh trùng train hoặc validation cũ. Đánh giá riêng từng checkpoint với D ≥ 0,5. Báo AP của MLP, tỷ lệ dương, entropy hai chiều và khoảng bootstrap theo lượt. Nếu thiếu một lớp, chỉ báo số lượng. Hai checkpoint đều thuộc họ A nên chưa đại diện cho mọi chính sách.

**Đã thu 3.220 nhánh hợp lệ từ 24 lượt gốc.** A11 không đến được hai mốc. Cả 46 mốc còn lại đều có đủ 7 hành động × 10 seed. Không dùng các nhãn này để huấn luyện lại mô hình.

| Checkpoint | Số nhánh | D ≥ 0,5 | AP MLP | AP điểm hằng | AP entropy thấp | AP entropy cao |
|---|---:|---:|---:|---:|---:|---:|
| [A11](results/A11.csv) | 1.540 | 8/22 | 0,369 | 0,364 | 0,610 | 0,284 |
| [A33](results/A33.csv) | 1.680 | 5/24 | 0,377 | 0,208 | 0,495 | 0,189 |

MLP gần điểm hằng trên A11 và cao hơn 0,169 trên A33. Xếp trạng thái theo entropy từ thấp lên cao đạt AP cao nhất trong hai bảng. Khi lấy mẫu lại 2.000 lần theo lượt gốc, cả bốn khoảng 95% cho chênh lệch giữa MLP và hai đối chứng điểm hằng, entropy thấp đều chứa 0. Các mẫu bootstrap không có nhãn dương được bỏ qua khi tính AP. Chưa đủ căn cứ khẳng định phương án nào hơn hẳn. Xem [khoảng bất định](results/README.md).

Trong 13 trạng thái quan trọng mới, 7 trạng thái có R dưới 0,0017. Chỉ 2/13 có R_cv trên 0,01, cả hai thuộc A11. Ở A11-52010-1, D = 0,7 và R_cv khoảng 0,033 nhưng u chỉ đạt 0,0013. Ngược lại, A11-52009-2 có u = 0,977 dù R chỉ khoảng 0,00028. R_cv có thể âm vì chọn nút trên 9 seed và đo trên seed còn lại. Những trường hợp này cho thấy cần kiểm tra riêng mục tiêu học và cách đổi u thành β.

## Việc nhóm có thể làm tiếp

- **Cúc** chấm một lần dự đoán mù Wave 1 đã khóa. Với PPO, chốt trước các seed và cách tổng hợp kết quả trên tập giữ riêng.
- **Chi** chốt cách xáo và điểm xuất phát chung cho lần chạy chính thức. Kiểm tra lại đầu vào của predictor trong khi train với ảnh thật.
- **Linh** giữ nguyên MLP đã khóa. Dùng A11, A33 để phân tích lỗi. Nếu dùng để chọn mô hình mới, cần tập độc lập khác để xác nhận.
- **Hiền** cùng Chi đối chiếu nhiều seed validation đã chốt trước, cân bằng ngân sách và thêm β hằng gần 0,0069 nếu muốn tách tác động của mức entropy trung bình. Chưa tăng lên hàng triệu bước theo kết quả thăm dò này.

## Thử nghiệm PPO ghép cặp

### Đối chiếu với bản tích hợp của Chi

Sau khi ghép commit `20aa70d`, [kiểm thử trên một batch tổng hợp](../../../../tests/test_hien_wave2.py) xác nhận [pilot](../../../../scripts/hien_beta_pilot.py) và [bản của Chi](../../../../mario_ppo/ppo_adaptive.py) cho trọng số trùng khớp khi dùng cùng u(s), cùng thứ tự minibatch và cùng trạng thái Adam ban đầu. Phép thử này kiểm tra công thức và cập nhật, chưa xác nhận hai lượt train thực tế sẽ giống nhau.

[Giao thức chính thức đã khóa của Chi](../../chi-verify-20261222/official-protocol.json) bắt đầu từ đúng trọng số chuyển giao 1-4 đã ghim, `global_step=0`, Adam mới; chạy năm nhánh trên ba seed train với 8.192 bước mỗi nhánh/seed. β-xáo dùng một hoán vị trên toàn rollout và giữ β đi cùng mẫu qua các minibatch/epoch. [Kế hoạch dry-run trước đó](../../chi-verify-20261222/adaptive-trial.json) là bản nháp một seed, xáo trong minibatch và đã được đánh dấu superseded. Pilot Kaggle vẫn là thí nghiệm khác: tiếp tục C11 và xáo một lần trên toàn bộ đợt thu mẫu. Không gộp hai thiết kế. Chưa có lượt chính thức nào được chạy.

### Thiết lập của pilot

Mục tiêu là kiểm tra lợi ích gắn hệ số entropy với đúng trạng thái. Mỗi phiên dùng một seed train 711, 712 hoặc 713, chạy ba nhánh từ cùng trọng số C11 và trạng thái Adam tại bước 503.808. Bộ chuẩn hóa thưởng và giả lập khởi động lại giống nhau. Mỗi nhánh có 8.192 bước mới, 4 môi trường × 256 bước × 8 đợt, 4 epoch, 8 minibatch, 256 cập nhật, lr cố định 0,00001.

1. PPO gốc dùng β = 0,01.
2. PPO thích ứng dùng β(s) = 0,003 + 0,027 × u(s), với CNN 1-4 và MLP đóng băng. Thành phần entropy bằng −mean[β(s)H(s)].
3. Đối chứng xáo β giữa các trạng thái trong cùng đợt bằng bộ sinh riêng. Giữ β đi cùng mẫu khi chia minibatch. Kiểm tra cùng ảnh, hành động đầu vào và cùng phân bố β ở đợt đầu. Những đợt sau có thể khác vì chính sách thay đổi.

Mỗi nhánh chấm 20 lượt seed 8102, tối đa 3.000 bước mỗi lượt với bộ chấm gốc. Báo riêng chi phí validation thực tế vì độ dài lượt khác nhau. Mỗi lần train là một đơn vị so sánh. Không gộp các lượt chấm thành nhiều seed train. So chênh lệch ghép cặp với cả hai đối chứng. Chưa dùng seed chấm cuối 9001–9003, chưa đổi checkpoint nộp.

Nếu β(s) hơn β cố định nhưng không hơn β xáo, chưa đủ bằng chứng về lợi ích gắn β với **đúng trạng thái**. Trung bình β trên 116 trạng thái predictor train khoảng 0,00636, khác 0,01. Chỉ so với β cố định sẽ trộn hai tác động. Đây là phép thử ngắn trên cùng mô hình khởi đầu. Quyết định train dài cần kết quả test mù của Cúc và xác nhận tích hợp của Chi.

## Tái hiện và bàn giao

Dùng môi trường riêng scikit-learn 1.9.0, NumPy 2.4.6 và joblib 1.6.0 để đọc MLP đã xác minh SHA-256. Môi trường PPO vẫn dùng NumPy 1.26.4. Mã xuất trọng số, bộ chuẩn hóa và hệ số chặn sang NPZ để CNN và MLP có thể chạy cùng tiến trình. Chênh lệch điểm tối đa so với 138 dự đoán gốc là 1,20 × 10⁻⁷.

```bash
python -m scripts.hien_predictor_audit
python -m scripts.hien_wave2_package A11 A33 711 712 713
python -m scripts.hien_wave2_package paired
python -m scripts.hien_wave2_results results/ppo-adaptive/hien-v2/wave2/results/evidence --dest tmp/pdfs/wave2/recheck
```

Chạy lệnh đầu bằng môi trường scikit-learn, ba lệnh sau bằng môi trường PPO trên Linux. Hai lệnh đóng gói chỉ cần khi muốn tạo lại mã chạy Kaggle. Các phiên riêng tư gồm [A11](https://www.kaggle.com/code/hiennguyen396/hien-wave2-a11-70ae865), [A33](https://www.kaggle.com/code/hiennguyen396/hien-wave2-a33-70ae865), [711](https://www.kaggle.com/code/hiennguyen396/hien-wave2-711-70ae865), [712](https://www.kaggle.com/code/hiennguyen396/hien-wave2-712-70ae865), [713](https://www.kaggle.com/code/hiennguyen396/hien-wave2-713-70ae865) và [chấm lại](https://www.kaggle.com/code/hiennguyen396/hien-wave2-paired-70ae865). Phiên cuối lấy trực tiếp đầu ra của 711, 712, 713. Bằng chứng trong Git đủ để tính lại bảng và không chứa trọng số PPO của pilot.
