# PPO cho Super Mario Bros

**Nhóm 10 · Học tăng cường và lập kế hoạch · Học kỳ 1, 2026–2027**
Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội

[Báo cáo 8 trang](bao-cao.pdf) · [Slide](slide_final.pdf) · [Video và JSON chấm điểm](danh-gia/) · [Hướng dẫn chạy](#chạy-dự-án)

Nhóm tự cài đặt các khối cốt lõi của **Proximal Policy Optimization (PPO)** để Mario học trực tiếp từ ảnh. Từ màn 1-1, nhóm chuyển trọng số sang lâu đài 1-4 rồi sang 2-4. Cả ba checkpoint đạt **20/20 lượt theo giao thức của đề**.

Trên màn 4-2, nhóm đặt thêm một câu hỏi. **Nếu biết lúc nào một nút bấm ảnh hưởng lớn đến cơ hội thắng, liệu PPO có thể dùng thông tin ấy để tự điều chỉnh mức khám phá?** Nhóm phát lại cùng tình huống với bảy hành động, học tín hiệu từ ảnh và đưa tín hiệu trở lại hàm mất mát PPO. Kết quả phụ thuộc vào seed và cách đánh giá. Các thử nghiệm hiện có chưa cho thấy hệ số thích ứng giúp Mario lấy thêm cờ một cách ổn định.

## Kết quả nộp bài

| Màn và checkpoint | Cách huấn luyện | Theo đề · seed 2026 | Bổ sung · seed 2026 | Bổ sung · seed 7 |
|---|---|---:|---:|---:|
| [1-1](checkpoints/1-1.pt) · bắt buộc | Cúc, học từ đầu, seed 1 | **20/20** | 100/100 | 18/20 |
| [1-4](checkpoints/1-4.pt) · chọn trong danh sách | Chi, chuyển từ 1-1, định hình thưởng, seed 2 | **20/20** | 100/100 | 20/20 |
| [2-4](checkpoints/2-4.pt) · điểm thưởng | Hiền, chuyển từ 1-4 rồi tiếp tục cùng màn, seed 1 | **20/20** | 98/100 | 20/20 |

Trong `runs/<màn>/` có trực tiếp `config.yaml`, `progress.csv` và `evals.csv`. Màn 2-4 có thêm lịch tiếp tục huấn luyện và cấu hình từng đoạn.

Mỗi checkpoint ở bước **3.002.368** của màn tương ứng. Tỷ lệ hoàn thành `flag_rate` bằng số lượt có `flag_get` chia cho số lượt chấm. Ngưỡng đạt là **16/20**. Mỗi lượt bắt đầu sau 0–30 bước NOOP, chính sách lấy mẫu hành động, tối đa 3.000 bước. Khi chấm, môi trường tắt định hình và chuẩn hóa phần thưởng. Cột 100 lượt dùng lại seed công khai. Seed 7 kiểm tra thêm độ nhạy sau khi chốt checkpoint.

[Cấu hình và log từng màn](runs/) · [Nguồn và SHA-256 của checkpoint](model_manifest.json) · [Bảng đánh giá và giới hạn](bao-cao.pdf)

## Mario học từ điểm ảnh như thế nào?

| Khối | Cách nhóm triển khai |
|---|---|
| [Tiền xử lý](mario_ppo/wrappers.py) và [môi trường](mario_ppo/env.py) | Trong `mo-supermario-v0`, lặp hành động tối đa 4 khung, lấy cực đại hai ảnh cuối, chuyển RGB 240 × 256 sang ảnh xám 84 × 84 và chồng 4 ảnh. Mạng chỉ nhận ảnh. |
| Phần thưởng | Lấy tích vô hướng của 5 thành phần tiến ngang, thời gian, chết, xu và hạ địch với trọng số `[1, 1, 2, 0.05, 0.05]`. Bản nộp 1-4 còn thưởng tiến độ và hoàn thành, phạt đứng yên và cắt lượt khi kẹt trong lúc train. |
| [Actor–critic](mario_ppo/model.py) | Ba lớp tích chập dùng chung và lớp 512 nút. Actor sinh logits cho 7 hành động `simple`. Critic ước lượng giá trị trạng thái. |
| [GAE và PPO](mario_ppo/ppo.py) | Khi kết thúc thật, giá trị tương lai bằng 0. Khi lượt bị cắt, nhóm lấy giá trị từ ảnh cuối trước reset. Cả hai trường hợp đều chặn truy hồi GAE qua biên lượt. Actor dùng lợi thế chuẩn hóa và mục tiêu có clip. Critic dùng mục tiêu từ lợi thế thô. |
| [Thu mẫu và ghi log](mario_ppo/train.py) | 16 môi trường × 256 bước = 4.096 mẫu mỗi rollout. Với 4 epoch và 8 minibatch mỗi epoch, PPO thực hiện 32 lần cập nhật minibatch. Ngân sách 3 triệu bước được làm tròn lên đủ 733 rollout. |

Ba bản nộp dùng CPU, 2 luồng Torch, γ = 0,99, λ = 0,95, PPO clip = 0,2, hệ số entropy β = 0,01, hệ số value loss = 0,25 và Adam với tốc độ học ban đầu 0,00025 giảm tuyến tính. Theo dõi return, x, tỷ lệ cờ, entropy, approxKL và clipfrac trong `progress.csv`. Các lần chấm 5 lượt giữa quá trình huấn luyện được ghi vào `evals.csv`.

## Những lựa chọn đã kiểm tra trên ba màn nộp

- **1-1 · Đổi hệ số chiết khấu.** Với hai seed train cho mỗi giá trị, γ = 0,90 đạt mốc 80% trong train sớm hơn. Lượt γ = 0,99 của Cúc có resume quanh 1M. Nhóm còn tách γ dùng trong GAE và γ dùng để chuẩn hóa thưởng. Khi thay riêng từng hệ số, kết quả phụ thuộc cả giá trị của hệ số còn lại. [Đường học](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/figures/bao-cao/gamma-rut-gon.png) · [Đối chứng tách γ](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/results/ppo-team-20261220/RESULTS.md)
- **1-4 · Chuyển giao hay học từ đầu?** Ở hai cặp cùng ngân sách, khởi tạo từ 1-1 giúp đến x ≥ 2.000 sớm hơn khoảng 49–95 nghìn bước. Chênh lệch tỷ lệ thắng cuối nhỏ. Bản Chi 3M và bản Linh 9,5M cùng đạt 100/100 nên nhóm chọn bản ít bước hơn. Các ứng viên khác nhau cả seed, ngân sách và shaping, nên chưa tách được tác động riêng của shaping. [Đường học](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/figures/bao-cao/chuyen-giao-2m.png) · [Khung hình trước khi thua](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/figures/bao-cao/that-bai-1-4.png)
- **2-4 · Tiếp tục huấn luyện.** Bản 1M đạt 88/100, bản 3M đạt 98/100. Đổi tổng ngân sách khi resume làm tốc độ học tăng trở lại, đồng thời KL và clipfrac tăng. Nhóm loại đoạn bước trùng khi ghép log sau gián đoạn. Cả số bước lẫn lịch học đã thay đổi. [Đường học](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/figures/bao-cao/2-4-duong-cong.png) · [Lịch resume](runs/2-4/resume_history.json)

## Nghiên cứu trên 4-2

### Vì sao đi xa hơn cờ vẫn thua?

Trong 100 lượt của một checkpoint thăm dò, 56 lượt kết thúc ở vùng warp tại x = 3.518–3.569, xa hơn tọa độ lấy cờ x ≈ 3.161. Nhóm kiểm tra liệu phần thưởng tiến độ có khuyến khích hành vi này bằng chín lượt train từ cùng nguồn 1-4. Mỗi lượt dùng 1.003.520 bước. Mỗi checkpoint được chấm trên ba seed, 20 lượt mỗi seed. [Phân bố vị trí cuối](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/figures/chi-x-cuoi-4-2-100-luot.png)

| Cách cộng thưởng tiến độ ngoài thưởng cơ sở | Seed train 11 | 22 | 33 | Tổng cờ |
|---|---:|---:|---:|---:|
| A · Không cộng thêm | 42/60 | 0/60 | 48/60 | 90/180 |
| B · Cộng 0,01 mỗi pixel lập kỷ lục x | 1/60 | 56/60 | 40/60 | 97/180 |
| C · Như B, dừng cộng sau x = 3.161 | 58/60 | 54/60 | 0/60 | 112/180 |

C dẫn đầu khi gộp, nhưng thay đổi từ B sang C lần lượt cho **+57, −2 và −40 cờ**. Seed 33 vẫn xuất hiện bẫy warp ở C. Ba seed cho thấy giới hạn của việc chọn cấu hình bằng một lần train. [Kết quả A/B/C và số bước mắc kẹt](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/results/ppo-team-20261220/RESULTS.md)

### Từ một nút bấm đến hệ số entropy theo trạng thái

Ở lượt 21 của Chi, bước 242, mạng dành 92,5% xác suất cho thả nút. Khi ép thả nút rồi trả quyền điều khiển cho mạng, Mario thắng **0/30**. Mỗi tổ hợp có nút nhảy A đạt **9/30** trên cùng bộ seed tiếp diễn. [Biểu đồ bảy hành động](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/results/ppo-validation/chi21/Chi-21-actions.png)

1. **Thu dữ liệu.** Pilot có 840 nhánh. Wave 1 dùng 100 lượt gốc, 9.450 nhánh. Với mỗi trạng thái, nhóm ép từng nút rồi đo tỷ lệ thắng `q(a)`. Nhãn chính dùng `D = max q(a) − min q(a) ≥ 0,5`. Ví dụ trên có D = 0,30, dưới ngưỡng. Khi chia tập và ước lượng bất định, đơn vị độc lập là lượt gốc. [Mã phân nhánh](scripts/ppo_validation/seven_action_branches.py) · [Giao thức](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/results/ppo-validation/holdout2/PROTOCOL.md)
2. **Học điểm quan trọng.** Mạng MLP dùng 512 đặc trưng ảnh để dự đoán `u(s)`. Tập chấm mù thứ hai có 92 trạng thái từ 47 lượt, 17 mẫu dương. PR-AUC đạt **0,284** với 116 trạng thái train, **0,250** với 226 trạng thái train và **0,381** khi ưu tiên entropy thấp. Hiệu mới trừ cũ là −0,035 với khoảng bootstrap 95% [−0,163 đến +0,055]. Chưa xác định được tác động của thêm dữ liệu. [Bảng chấm](results/ppo-validation/holdout2/RESULTS.md) · [Dự đoán và lịch sử khóa](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/results/ppo-adaptive/hien-v2/wave2/linh-holdout2-submission/README.md)
3. **Đưa tín hiệu vào PPO.** Nhóm đóng băng mạng dự đoán và chọn quy tắc `β(s) = 0,003 + 0,027 × u(s)`. Thành phần entropy trong loss là `−mean(β(s) × H(s))`. Nhóm học điểm quan trọng từ ảnh. Việc tăng khám phá tại điểm quan trọng là giả thuyết được kiểm tra bằng số cờ. Đối chứng xáo hoán đổi β giữa các trạng thái trong rollout. [Hàm loss và đối chứng](mario_ppo/ppo_adaptive.py)

### Mario có lấy thêm cờ?

Từ C11 đã biết chơi 4-2, nhóm train thêm 8.192 bước cho mỗi cấu hình trên từng seed 711, 712, 713. Mỗi ô là tổng số cờ từ ba lần train, mỗi lần chấm 20 lượt.

| Cách chấm cùng 9 checkpoint | β cố định 0,01 | β theo trạng thái | β xáo |
|---|---:|---:|---:|
| Validation ban đầu | **27/60** | 19/60 | 17/60 |
| Đặt lại seed lấy mẫu ở đầu mỗi lượt | 21/60 | **28/60** | 23/60 |

Hàng thứ hai là kiểm tra độ nhạy thực hiện sau khi xem kết quả đầu. Thứ hạng đảo chiều dù giữ nguyên trọng số. β thích ứng trung bình khoảng 0,0069, nên so với 0,01 còn có khác biệt về mức khám phá chung. [Kết quả từng seed](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/results/ppo-adaptive/hien-v2/wave2/results/README.md)

- **Chuyển từ 1-4 sang 4-2.** Năm nhánh gồm PPO gốc, β cao, β bằng trung bình train, β xáo và β theo trạng thái. Mỗi nhánh đạt 0/180 trên holdout. 8.192 bước trong thiết lập này chỉ đủ hai rollout. Ở pilot UCB/PBT trước đó, cả 28 lượt kiểm đều đạt tỷ lệ 1,0. Hai phép thử đều thiếu khả năng phân biệt phương án. [Chấm độc lập](results/ppo-validation/round3-holdout/RESULTS.md) · [Pilot](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/results/ppo-adaptive/REPORT.md)
- **Tìm tốc độ học và β cố định cho cả lượt.** Random search chọn được ứng viên đạt 27/40 trên validation, mốc gốc đạt 1/40. Train lại trên seed 201–203 cho **59/180** so với **109/180** của mốc gốc. Nhóm đã viết mã Bayesian Optimization. Bảng hiện tại ghi nhận 0/5 lượt đề xuất Bayes tiếp theo. [Kết quả tìm kiếm](results/ppo-validation/bayes/RESULTS.md) · [Mã tìm kiếm](scripts/ppo_validation/bayesian_search.py)

Câu hỏi còn mở là khi nào cần khám phá thêm và khi nào nên củng cố hành động tốt đã biết. Thử nghiệm kế tiếp có thể so β theo trạng thái với β xáo và β cố định bằng trung bình train trên một checkpoint còn cả thắng lẫn thua, cùng seed và ngân sách.

## Chạy dự án

### Cài đặt và kiểm thử

Nhóm dùng Python 3.12 trên Ubuntu/WSL và Kaggle. Cần trình biên dịch C++ cho `nes-py`. Trên WSL, đặt repo trong thư mục Linux như `~/projects`. Các lệnh dưới đây dùng Bash và chạy từ thư mục gốc sau khi giải nén.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plot,predictor]"
python -m pytest -q
```

Gói `plot` cài Matplotlib, `predictor` cài scikit-learn và joblib. Ở commit `e742268`, nhóm chạy trên Ubuntu WSL, Python 3.12, đạt **226/226 test** trong 142,17 giây với một cảnh báo. Trong đó bảy tệp kiểm tra wrapper, model, GAE, PPO, pipeline, shaping và biểu đồ có 44 test. [Phụ thuộc](pyproject.toml) · [Bộ kiểm thử](tests/)

### Chấm lại ba bản nộp

```bash
mkdir -p runs/evaluation
for level in 1-1 1-4 2-4
do
  python -m mario_ppo.evaluate --ckpt "checkpoints/$level.pt" \
    --level "$level" --episodes 20 --seed 2026 \
    --out "runs/evaluation/$level.json" --video "runs/evaluation/$level.mp4"
done
```

### Huấn luyện và chuyển giao

[Cấu hình mặc định](configs/default.yaml) dùng γ = 0,9 và 5 triệu bước. Ví dụ dưới đây chọn γ = 0,99 và mục tiêu 3 triệu cho 1-1. Lệnh thứ hai tạo điểm xuất phát cho 1-4 từ checkpoint đã nộp, đặt bước về 0 và tạo Adam mới. Lệnh cuối dùng cấu hình shaping của Chi và ghi log vào thư mục mới.

```bash
python -m mario_ppo.train level=1-1 device=cpu seed=1 algo.gamma=0.99 algo.total_steps=3000000
python -m scripts.chuyen_giao checkpoints/1-1.pt runs/transfer/from-1-1.pt
python -m mario_ppo.train --config runs/1-4/config.yaml \
  resume=runs/transfer/from-1-1.pt run_dir=runs/1-4/reproduce-chi
```

Khi **tiếp tục cùng màn**, `resume` khôi phục cả trọng số, Adam và số bước. Đặt `algo.total_steps` bằng tổng đích tích lũy. Các cấu hình lưu trong log chứa đường dẫn của máy huấn luyện, cần ghi đè `resume` và `run_dir` khi chạy ở máy khác. Để theo đúng lịch chạy 2-4, xem [ba cấu hình từng đoạn](runs/2-4/source_segments/) và [lịch sử ghép log](runs/2-4/resume_history.json). Lệnh huấn luyện thông thường dùng PPO gốc. Thử nghiệm thích ứng có [chương trình riêng](scripts/chi_adaptive_train.py) và [giao thức riêng](results/ppo-adaptive/chi-verify-20261222/official-protocol.json).

Bộ dự đoán dùng lại `checkpoints/1-4.pt`. Khi giải nén, trình nạp kiểm tra SHA-256 theo giao thức gốc. Các cấu hình và log lưu đường dẫn trên máy huấn luyện.

## Thành viên và đóng góp

| Thành viên | MSSV | Đóng góp |
|---|---|---|
| Nguyễn Thị Hiền | 24022321 | Wrapper, train và resume 2-4, thu dữ liệu phân nhánh, thử nghiệm C11 và kiểm tra gói nộp |
| Vũ Hoàng Diệu Linh | 24022387 | CNN actor–critic, so sánh γ, mô hình dự đoán từ ảnh, bàn giao dự đoán mù, báo cáo |
| Nguyễn Thị Thu Cúc | 24022273 | GAE, critic, KL, đối chứng chuyển giao, tìm tham số, thiết kế giao thức và chấm độc lập |
| Lê Hồng Phương Chi | 24022270 | Mục tiêu và cập nhật PPO, định hình thưởng, phân tích thất bại, tích hợp β theo trạng thái và đối chứng xáo |

[Kế hoạch thực nghiệm ban đầu](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/ke-hoach-thuc-nghiem-ppo.md) · [Phân công nghiên cứu PPO tự điều chỉnh](https://github.com/studie-e/Mario-and-Peaches/blob/d5a7efa/docs/ke-hoach-phan-cong-ppo-tu-dieu-chinh.md)
