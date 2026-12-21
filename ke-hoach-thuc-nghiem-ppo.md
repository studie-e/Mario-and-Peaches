# Nhóm 10 · Vì sao Mario học cách đi xa rồi lại trượt đích?

**Kế hoạch thực nghiệm từ 18/12/2026 · 4 người · 4 buổi đề xuất**

**Cập nhật 20/12 · Cả nhóm** đã có [phân tích, demo và hướng dẫn tái hiện](results/ppo-team-20261220/README.md). [Phát lại 100 lượt](results/hien-4-2-replay-20261220/README.md) đo được 91.523/127.592 bước trong dải warp (71,7%). Số liệu 87,3% bên dưới tính cả đường đến warp. Đã khởi động hàng đợi tuần tự gồm 9 lượt 4-2 và 8 lượt gamma trên 1-1, bắt đầu bằng A seed 11. [Bảng kết quả](results/ppo-team-20261220/RESULTS.md) chỉ ghi các model đã chấm đủ.

Hãy mở phần bảo vệ bằng hai đoạn chơi của cùng checkpoint 4-2. Dừng hình khi một lượt lấy cờ ở x = 3.161 và lượt kia đi xa hơn, tới warp zone rồi hết giờ. Hỏi cả lớp “Nếu chỉ nhìn vị trí x, bạn sẽ chọn lượt nào?” Sau đó cho xem từng thành phần thưởng mà PPO thực sự nhận.

**Câu hỏi chính:** thưởng thêm cho mỗi kỷ lục vị trí có khiến Mario ưu tiên nhánh phụ trên 4-2? **Câu hỏi đi kèm:** liệu chính cách nhóm đo kết quả giữa buổi train có làm thay đổi mô hình? Phần thứ hai đã có phép thử chạy được. Phần thứ nhất cần đối chứng mới.

## 1. Ba phát hiện từ chính kho mã

### 1.1. Đếm theo lượt và đếm theo bước cho hai góc nhìn khác nhau

Ở [checkpoint 4-2 của Chi tại 1.003.520 bước](runs/4-2/chi/evaluation_100.json), seed 2026, nhóm thắng 6/100. Tính lại từ hai mảng x_pos và steps, bỏ các bước chờ NOOP ban đầu.

| Nhóm theo vị trí kết thúc | Số lượt | Số bước trung bình mỗi lượt |
|---|---:|---:|
| Dải warp 3.518–3.569 | 56 | 1.990 |
| Tại x = 3.161 | 6 | 417 |
| Các vị trí khác | 38 | 360 |

**56% số lượt tiêu tốn 111.427/127.592 = 87,3% số bước đánh giá.** Đây là tổng độ dài của các lượt kết thúc ở warp, bao gồm cả hành trình đến đó. Muốn biết bao nhiêu bước thực sự ở trong warp, cần ghi x theo từng bước. Khi train, luật cắt sau 150 bước không tiến còn làm thay đổi độ dài lượt. Vì vậy phải đo lại tỷ trọng trên dữ liệu train.

Có thể tái tính con số trên từ thư mục gốc.

~~~python
import json
from pathlib import Path

data = json.loads(Path("runs/4-2/chi/evaluation_100.json").read_text())
warp = [n for x, n in zip(data["x_pos"], data["steps"]) if 3518 <= x <= 3569]
print(len(warp), sum(warp), sum(data["steps"]))
~~~

[Log 5 lượt mỗi mốc](runs/4-2/chi/evals.csv) cho thấy ở cả 2,5M và 3M, cả năm tọa độ cuối đều nằm trong dải warp. Đây là dấu hiệu để điều tra. Phép chấm 6/100 thuộc bản 1M. [Cấu hình cũ](runs/4-2/chi/config.yaml) đặt lịch 5M, nên checkpoint 1M cũ chỉ dùng làm mốc tham khảo khi chạy lịch mới.

### 1.2. Chỉ bật đánh giá giữa chừng cũng làm thay đổi trọng số

[train.py](mario_ppo/train.py) lưu checkpoint rồi gọi [run_episodes](mario_ppo/evaluate.py). Hàm này gọi torch.manual_seed và lấy mẫu hành động. Khi quay lại, [actor](mario_ppo/model.py) còn lấy mẫu và [PPO](mario_ppo/ppo.py) còn xáo minibatch bằng torch.randperm. Nếu chia sẻ trạng thái sinh số ngẫu nhiên, số lượt chấm giữa chừng có thể đổi cả dữ liệu học tiếp.

Đã chạy kiểm tra trên CPU, màn 1-1, seed train 11, 1 luồng Torch, 2 môi trường × 16 bước, 2 minibatch, 1 epoch. Hai nhánh chỉ khác eval_episodes = 0 hoặc 1, tối đa 20 bước đánh giá, checkpoint mỗi 32 bước, tắt video.

| Cách gọi đánh giá | Số tensor khác ở bước 32 | Số tensor khác ở bước 64 | Sai khác tuyệt đối lớn nhất ở bước 64 |
|---|---:|---:|---:|
| Trước sửa, bản 009d09b | 0/12 | 12/12 | 0,00035143 |
| Bọc riêng lần chấm bằng torch.random.fork_rng() | 0/12 | 0/12 | 0 |

Checkpoint 32 được ghi trước lần chấm đầu, nên khác biệt chỉ hiện ra ở checkpoint sau. Phép thử chứng minh ảnh hưởng lên quỹ đạo cập nhật trong cấu hình nhỏ này. Ảnh hưởng lên tỷ lệ thắng dài hạn còn phải đo. Tách RNG cũng chưa tái tạo được trạng thái giả lập, bộ chuẩn hóa và cửa sổ episode qua một lần resume.

Chạy lại [test hồi quy](tests/test_pipeline.py) bằng lệnh sau trong môi trường Python của nhóm.

~~~bash
python -m pytest -q tests/test_pipeline.py -k checkpoint_eval_preserves_training_rng
~~~

### 1.3. Trong thí nghiệm γ cũ, một tham số tác động hai nơi

Trước đây algo.gamma vừa đi vào compute_gae vừa đi vào [NormalizeReward](mario_ppo/env.py). Khi đổi 0,90 thành 0,99, nhóm đồng thời thay trọng số của phần thưởng tương lai và cách ước lượng thang phần thưởng dùng để cập nhật mạng. Kết quả cũ vẫn mô tả hai cấu hình tổng thể. Muốn giải thích vai trò từng cơ chế thì cần tách chúng.

Bản thử cho phép đặt env.gamma riêng. Đã kiểm tra trên môi trường thực với algo.gamma = 0,90, lần lượt lấy được 0,90 khi dùng mặc định và 0,99 khi đặt env.gamma = 0,99. Khi bỏ qua, mặc định vẫn lấy algo.gamma. Trong thử nghiệm 4-2 dưới đây cố định cả hai ở 0,99. Đặt tên hai đại lượng rõ ràng trong bảng kết quả.

## 2. Thí nghiệm chính trên 4-2

### Bước A · Kiểm tra phần thưởng trên cùng một đường đi trước khi train

**Chi và Hiền** lấy checkpoint [1M](runs/4-2/chi/checkpoint_1m.pt) và chạy một script chẩn đoán riêng. Dùng đúng thứ tự seed, NOOP và lấy mẫu hành động của evaluate.py. Ghi lại ít nhất một lượt chạm cờ và một lượt kết thúc ở warp. Đối chiếu x cuối, số bước, tổng thắng với JSON cũ trước khi dùng hình.

- Lưu mỗi bước gồm số lượt, bước, hành động, x, cờ, trạng thái kết thúc, vector thưởng gốc và từng khoản shaping. Lưu ba khung hình quanh chỗ rẽ. Dùng flag_get để xác định thắng. Vị trí cuối chỉ giúp phân nhóm.
- Trong [CastleRewardShaping](mario_ppo/wrappers.py), bonus được cộng vào phần tử 0 trước ScalarizeReward. Với trọng số x = 1, thưởng tiến ngang cơ sở khoảng 0,033/pixel, còn phá kỷ lục thêm 0,01/pixel hợp lệ. Đặt trọng số x về 0 ở chỗ này sẽ vô tình xóa cả thưởng cờ và phạt kẹt. Tách log trước khi cộng.
- Phát lại cùng chuỗi hành động, tính lại thưởng A/B/C bên dưới. Vẽ tổng tích lũy trước chuẩn hóa và tổng có chiết khấu từ điểm rẽ. Chốt cùng một điểm bắt đầu, dừng đúng khi luật cắt kích hoạt. Đo thêm tỷ lệ bước ở warp khi train bằng số bước có x trong dải chia tổng bước thu.
- Nếu nhánh warp nhận thưởng thấp hơn mà vẫn được chọn, xem lại tần suất từng hành động, cơ hội khám phá đường về đích và dự báo của critic tại chỗ rẽ. Tính thưởng lại trên đường cũ chỉ trả lời câu hỏi về tín hiệu thưởng. Muốn đo tác động lên hành vi phải huấn luyện lại.

### Bước B · Ba cách thưởng, ba seed train

Mọi nhánh cùng nạp trọng số [1-4 của Chi](best_models/1-4/selected-20261204/checkpoint.pt), khởi tạo Adam mới, bước 0. Cố định thưởng cờ +10, phạt 0,05 sau 30 bước không tiến, cắt ở 150 bước, thưởng cơ sở, chuẩn hóa, γ = 0,99, λ = 0,95, clip = 0,2. Dùng seed 11, 22, 33 cho cả ba nhánh. So sánh theo từng seed.

| Nhánh | Thứ duy nhất thay đổi | Câu hỏi |
|---|---|---|
| A | Bonus kỷ lục x bằng 0 | Khi vẫn có thưởng x cơ sở, Mario còn vào warp bao nhiêu lần? |
| B | Bonus +0,01/pixel kỷ lục, đúng luật cũ | Cộng bonus có làm tăng tỷ lệ vào warp so với A? |
| C | Như B, chỉ tính phần tiến độ tới x = 3.161 | Phần bonus vượt tọa độ đích đóng góp bao nhiêu? |

**C là phép thử riêng cho bản đồ 4-2.** Mốc 3.161 lấy từ dữ liệu đã quan sát. Chỉ dùng trong wrapper train. Thưởng theo x cơ sở vẫn tồn tại ở cả ba nhánh. Nếu A, B, C giống nhau thì chưa thể loại trừ tác động của chính thưởng cơ sở.

Chi thêm tùy chọn env.shaping_progress_cap vào wrapper và truyền từ khối train của make_env. Với một bước phá kỷ lục hợp lệ, tính số pixel được thưởng bằng max(0, min(x, cap) − min(best_x, cap)). Giữ best_x thực, kiểm tra nhảy x bất thường và bộ đếm kẹt như cũ. Mặc định bỏ trống cap. Test bước 3.159 → 3.165 được thưởng 2 pixel, đi lùi rồi quay lại được 0, vượt cap vẫn có thể tiến thật và nhận thưởng cờ.

### Bước C · Khóa giao thức trước khi xem kết quả

1. Mỗi lượt train mới có lịch 1.000.000 bước từ đầu, checkpoint 503.808 và 1.003.520 do rollout 4.096 mẫu. Dùng checkpoint cuối để so chính. Khóa phiên bản code, hash nguồn và cấu hình trước khi chia máy.
2. Chạy A/B/C seed 11 trước. Kiểm tra log thành phần, sự kiện cắt, bị kẹt, video và môi trường đánh giá sạch. Nếu phát hiện lỗi, sửa và chạy lại đủ bộ bị ảnh hưởng. Giữ kết quả thấp khi quy trình đúng.
3. Hoàn tất seed 22 và 33. Từng checkpoint cuối được chấm 20 lượt seed 2026 và 20 lượt mỗi seed 123, 731. Dùng hai seed mới sau khi chốt cấu hình. Đánh giá 5 lượt giữa train chỉ phục vụ theo dõi.
4. Chỉ số chính là tỷ lệ lấy cờ. Báo cáo cả ba chênh lệch B−A và C−B theo seed train, kèm số lượt vào warp, tỷ lệ bị cắt, số bước đến lần thắng đầu và tỷ trọng bước thực ở warp. Mỗi model có 60 lượt chấm, ba seed train là ba lần học độc lập. Cùng seed đánh giá tạo cùng chuỗi NOOP, còn chuỗi hành động có thể lệch khi độ dài lượt khác nhau.
5. Nếu C giảm vào warp nhưng số thắng đứng yên, kiểm tra số lượt chết trước ống và cụm x ≈ 2.866. Nếu cả ba ít khi tới chỗ rẽ, báo cáo thêm tỷ lệ tới được khu vực đó. Khi ấy thử nghiệm chưa đủ sức phân biệt hai nhánh đường. Nếu kết quả đổi dấu theo seed, trình bày cả ba cặp.

### Lệnh khởi động trên Ubuntu

Hàng đợi hiện dùng `python -m scripts.ppo_suite`. Để xem tiến độ dùng `python -m scripts.ppo_status --watch`. Lệnh bên dưới minh họa chạy lẻ **A, seed 11** từ thư mục gốc. B đổi bonus thành 0.01 và đổi tên thư mục. C dùng bonus 0.01 và thêm `env.shaping_progress_cap=3161`. Giữ `env.seeded_noops=true` ở cả ba nhánh để tái lập chuỗi NOOP qua các lần reset.

~~~bash
python scripts/chuyen_giao.py best_models/1-4/selected-20261204/checkpoint.pt checkpoints/exp42-start.pt
python -m mario_ppo.train level=4-2 seed=11 device=cpu torch_threads=2 \
  resume=checkpoints/exp42-start.pt run_dir=runs/4-2/exp-A-s11 \
  algo.num_envs=16 algo.num_steps=256 algo.total_steps=1000000 \
  algo.gamma=0.99 env.gamma=0.99 env.seeded_noops=true env.shaping_flag_bonus=10 \
  env.shaping_progress_bonus=0 env.shaping_stall_grace_steps=30 \
  env.shaping_stall_penalty=0.05 env.max_no_progress_steps=150 \
  checkpoint_every=500000 eval_episodes=5 video=false
python -m mario_ppo.evaluate --level 4-2 --episodes 20 --seed 2026 \
  --ckpt runs/4-2/exp-A-s11/checkpoints/step_001003520.pt \
  --out runs/4-2/exp-A-s11/eval-2026.json
~~~

Đặt run_dir mới cho mỗi lượt vì bộ ghi CSV nối tiếp dữ liệu cũ. Trước khi chạy dài, dùng thư mục thử riêng và đặt algo.total_steps=8192, checkpoint_every=4096, eval_episodes=1. So sánh đúng cấu hình đã lưu và log thực tế.

## 3. Chia việc để bốn người cùng có đóng góp kỹ thuật

| Người | Việc làm ngay | Bằng chứng cần bàn giao |
|---|---|---|
| Hiền | Tách RNG, kiểm tra cùng seed, bổ sung log từng lượt trong train.py tại final_info, ghi riêng lý do cắt do kẹt và phần thưởng trước chuẩn hóa. | Test tái lập, CSV có seed, môi trường, số lượt, bước và lý do kết thúc. Kiểm tra độc lập hash và lệnh chấm. |
| Linh | Viết script đọc log, so sánh tỷ lệ tính theo lượt và theo bước. Đo entropy và xác suất từng nút trên cùng bộ ảnh sát chỗ rẽ. | Một hình ba cặp seed, một hình phân phối hành động và hai đoạn video cùng vị trí. |
| Cúc | Phụ trách đối chứng, kiểm tra γ của GAE và chuẩn hóa, kiểm tra bootstrap khi cắt. Tính lại thưởng chiết khấu từng đoạn. | Bảng B−A, C−B, kết luận kèm giới hạn và phản ví dụ nếu có. |
| Chi | Viết cap, test biên và log từng khoản shaping. Dùng phát lại để tìm đúng lượt vào warp và lượt lấy cờ. | Code wrapper, test đi lùi, vượt cap, thưởng cờ và 150 bước kẹt. Bảng phân rã thưởng của hai đường. |

**Buổi 1** chạy test RNG, tái hiện tình huống, khóa cách đo và thử 8.192 bước. **Buổi 2** chạy ba nhánh seed 11, đọc log chéo. **Buổi 3** lặp hai seed còn lại, chấm và so sánh. **Buổi 4** chọn hình, tập demo và trình bày kết quả bất ngờ nhất.

Mỗi máy phụ trách trọn một seed với A/B/C, đảo thứ tự chạy giữa máy. Máy thứ tư chấm, tái hiện và tổng hợp. Với 100–140 bước/giây, 9 lượt tốn khoảng 18–25 giờ máy, tương đương 6–8,4 giờ train trên ba máy chạy song song, cộng riêng thời gian đánh giá. Nếu chỉ có một tối ngắn, ưu tiên A/B trên hai seed, dùng C sau khi có đủ thời gian. Các lượt mới phục vụ nghiên cứu màn ngoài danh sách.

## 4. Hai hướng đào sâu sau thí nghiệm chính

### Nếu muốn giải thích kết quả γ cũ

Làm ma trận 2 × 2 trên 1-1, algo.gamma và env.gamma mỗi tham số nhận 0,90 hoặc 0,99. Cùng hai seed, lịch 1M và cấu hình còn lại. So sánh từng hàng rồi từng cột. Đo diện tích dưới đường tỷ lệ thắng theo bước, thời điểm đầu đạt 0,8 và kết quả chấm cuối. Ghi “chưa đạt trong 1M” nếu thiếu mốc. Kèm độ lệch chuẩn thưởng trước/sau chuẩn hóa. Đây là 8 lượt chạy thêm, chỉ thực hiện khi nhóm còn ngân sách.

### Nếu muốn biết mô hình thật sự dùng chuyển động thế nào

Dùng ảnh đã ghi trước cú nhảy ở 1-4. Đưa vào mạng đông cứng ba đầu vào gồm bốn ảnh đúng thứ tự, bốn bản sao ảnh cuối và ba ảnh đầu đảo thứ tự trong khi giữ nguyên ảnh cuối. Đo thay đổi xác suất các hành động có nút A và giá trị critic trên cùng thời điểm. So với đoạn chạy thẳng. Một kết quả thú vị là hai mạng cùng thắng 100/100 nhưng phản ứng khác nhau khi mất lịch sử. Đây là phép đo độ nhạy ngoại tuyến, ảnh biến đổi có thể nằm ngoài phân phối train. Muốn kết luận về lợi ích của lịch sử cần đối chứng train trên ảnh lặp. Giữ giao thức chấm chính thức của đề.

## 5. Điều cần trình bày trước thầy

- **Demo 1 phút** cho lớp dự đoán xem thay số lượt chấm giữa train có làm đổi trọng số hay không. Hiện bảng bước 32/64, chạy test hồi quy và chỉ ra dòng đặt seed.
- **Demo 2 phút** đặt hai đường đi 4-2 cạnh nhau, hiển thị x, cờ và các khoản thưởng. Cho thấy 56% lượt chiếm 87,3% số bước đánh giá, rồi đối chiếu với số đo thực trong train.
- **Kết luận** đưa ra một nhận định có thể bị bác bỏ, chỉ vào kết quả theo từng seed và nói rõ điều gì khiến nhóm đổi ý. Kể cả khi sửa thưởng không tăng tỷ lệ thắng, nhóm vẫn có thể xác định giả thuyết nào đã bị loại và cơ chế nào cần kiểm tiếp.

Mọi lần chấm chính thức dùng evaluate.py gốc, tắt shaping và chuẩn hóa trong eval. Mạng chỉ nhận ảnh. Dùng trọng số của nhóm. Lưu thí nghiệm mới riêng với mã phiên bản, cấu hình, log, JSON và checkpoint. Việc chọn bản nộp lại sẽ do nhóm quyết định sau khi xem kết quả.
