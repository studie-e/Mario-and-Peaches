<div align="center">

# PPO CHO SUPER MARIO BROS

Tác tử **Proximal Policy Optimization (PPO)** điều khiển Mario trực tiếp từ chuỗi ảnh, kết hợp huấn luyện song song, học chuyển giao giữa các màn và reward shaping trong môi trường train.

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-PPO-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-39%2F39-passing-brightgreen)

</div>

---

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Môi trường và dữ liệu vào](#2-môi-trường-và-dữ-liệu-vào)
3. [Kiến trúc hệ thống](#3-kiến-trúc-hệ-thống)
4. [Thuật toán và thí nghiệm](#4-thuật-toán-và-thí-nghiệm)
5. [Kết quả](#5-kết-quả)
6. [Đánh giá](#6-đánh-giá)
7. [Cấu trúc thư mục](#7-cấu-trúc-thư-mục)
8. [Cài đặt và chạy dự án](#8-cài-đặt-và-chạy-dự-án)
9. [Giới hạn và thành viên](#9-giới-hạn-và-thành-viên)

---

## 1. Tóm tắt

Dự án được thực hiện cho bài tập lớn cuối kì môn **Học tăng cường và lập kế hoạch**. Nhóm tự cài đặt các khối tiền xử lý ảnh, mạng actor–critic, Generalized Advantage Estimation (GAE) và vòng cập nhật PPO.

Mục tiêu chính gồm:

- huấn luyện tác tử vượt màn nền **1-1** từ điểm ảnh;
- dùng trọng số đã học để chuyển giao sang màn thưởng **1-4**;
- kiểm tra khả năng chuyển giao tiếp sang màn ngoài danh sách **2-4**;
- so sánh hệ số chiết khấu, huấn luyện từ đầu, học chuyển giao và reward shaping.

Ba checkpoint chốt đều dùng 16 môi trường song song và đạt ít nhất 98/100 lượt hoàn thành trong đánh giá bổ sung với seed 2026.

## 2. Môi trường và dữ liệu vào

Tác tử chạy trong `mo-supermario-v0` với tập 7 hành động `SIMPLE_MOVEMENT`.

### Tiền xử lý quan sát

- `FrameSkip`: lặp hành động tối đa 4 khung hình và lấy cực đại hai khung cuối.
- `GrayResize`: chuyển ảnh RGB `240 × 256 × 3` thành ảnh xám `84 × 84`.
- `FrameStack`: chồng 4 ảnh liên tiếp thành tensor `(4, 84, 84)`.
- `ScalarizeReward`: tổng hợp vector reward của môi trường thành một giá trị vô hướng.

Reward shaping chỉ hoạt động khi train. `evaluate.py` luôn dùng môi trường chuẩn, tắt shaping và chuẩn hóa reward.

## 3. Kiến trúc hệ thống

Pipeline huấn luyện gồm năm bước:

1. tạo nhiều môi trường Mario chạy song song;
2. tiền xử lý và chồng các khung hình;
3. mạng CNN actor–critic sinh phân phối hành động và giá trị trạng thái;
4. thu rollout, tính GAE và return;
5. cập nhật PPO theo minibatch rồi lưu log, checkpoint và video.

Mạng dùng ba lớp convolution, một lớp ẩn 512 nút và hai đầu ra độc lập:

- **actor** sinh logits cho 7 hành động;
- **critic** ước lượng giá trị trạng thái `V(s)`.

## 4. Thuật toán và thí nghiệm

PPO giới hạn mức thay đổi chính sách bằng clipped surrogate objective. Cấu hình chốt dùng `gamma = 0.99`, `gae_lambda = 0.95`, `clip_coef = 0.2`, 16 môi trường, rollout 256 bước và 4 epoch cập nhật.

Các thí nghiệm chính:

- so sánh `gamma = 0.9` và `gamma = 0.99` trên hai seed ở màn 1-1;
- so sánh học chuyển giao và huấn luyện từ đầu trên màn 1-4;
- phân tích vị trí kết thúc thất bại để thiết kế shaping cho 1-4;
- resume từ checkpoint 1M lên 3M bước ở màn 2-4.

Mỗi rollout chứa `16 × 256 = 4.096` bước, vì vậy ngân sách 3M dừng tại checkpoint đầu tiên vượt ngưỡng: **3.002.368 bước**.

## 5. Kết quả

| Màn | Nguồn checkpoint | Bước train | 20 lượt | 100 lượt |
|---|---|---:|---:|---:|
| 1-1 | Cúc, seed 1 | 3.002.368 | **20/20** | **100/100** |
| 1-4 | Chi, chuyển giao + shaping, seed 2 | 3.002.368 | **20/20** | **100/100** |
| 2-4 | Hiền, chuyển giao + resume, seed 1 | 3.002.368 | **20/20** | **98/100** |

Nhóm chọn checkpoint 1-4 của Chi vì checkpoint này đồng hạng 100/100 với bản của Linh nhưng dùng ít bước train hơn. Kết quả này phục vụ chọn model nộp và không chứng minh một phương pháp có xác suất thành công cao hơn trên mọi seed.

Báo cáo đầy đủ nằm tại [`report.pdf`](report.pdf). Bản trình chiếu 10 phút nằm tại [`nop-bai/trinh-chieu.pdf`](nop-bai/trinh-chieu.pdf).

## 6. Đánh giá

### Chạy giao thức chấm 20 lượt

```bash
python -m mario_ppo.evaluate \
  --ckpt best_models/1-4/selected-20261204/checkpoint.pt \
  --level 1-4 \
  --episodes 20 \
  --seed 2026 \
  --out ket-qua-1-4.json \
  --video 1-4.mp4
```

Checkpoint được coi là giải được màn khi `flag_rate >= 0.8`, tương đương ít nhất 16/20 lượt chạm cờ.

### Chạy kiểm thử mã nguồn

```bash
pytest -q
```

Kho mã hiện vượt qua **39/39** bài kiểm tra cho wrapper, mạng actor–critic, GAE, PPO, pipeline và reward shaping.

## 7. Cấu trúc thư mục

```text
final/
├── mario_ppo/              # Mã nguồn môi trường, model, PPO, train và evaluate
├── tests/                  # 39 bài kiểm tra tự động
├── configs/                # Cấu hình mặc định và các thí nghiệm
├── scripts/                # Chấm điểm, vẽ đồ thị, chuyển giao và đóng gói
├── notebooks/              # Notebook huấn luyện trên Kaggle
├── runs/                   # Log và checkpoint của các lần train
├── results/                # JSON so sánh và đánh giá độc lập
├── best_models/            # Ba checkpoint được chốt cùng config và CSV
├── figures/                # Biểu đồ dùng trong báo cáo
├── nop-bai/                # Hiện vật đã chọn để đóng gói nộp
├── pyproject.toml          # Dependency và cấu hình package
├── report.pdf              # Báo cáo cuối cùng
└── README.md
```

## 8. Cài đặt và chạy dự án

### Yêu cầu hệ thống

- Python 3.10–3.12;
- trình biên dịch C++ để cài `nes-py`;
- Linux hoặc Kaggle cho huấn luyện song song nhiều môi trường.

### Cài đặt

```bash
git clone https://github.com/studie-e/Mario-and-Peaches.git
cd Mario-and-Peaches
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

Để vẽ biểu đồ, cài thêm dependency tùy chọn:

```bash
pip install -e ".[plot]"
```

### Huấn luyện

```bash
# Train màn 1-1 với cấu hình mặc định
python -m mario_ppo.train

# Train màn 1-4 với tham số ghi đè
python -m mario_ppo.train level=1-4 algo.total_steps=3000000 seed=2

# Resume từ checkpoint
python -m mario_ppo.train resume=runs/1-4/<run>/checkpoints/step_001003520.pt
```

Trên Windows, đặt `algo.num_envs=1` để thử nhanh. Các lượt train chính chạy trên Linux/Kaggle với 16 môi trường.

### Kiểm tra và đóng gói bài nộp

```bash
python scripts/dong_goi.py 10 --kiem-tra
python scripts/dong_goi.py 10
```

## 9. Giới hạn và thành viên

### Giới hạn

- Các so sánh `gamma`, chuyển giao và shaping mới dùng ít seed train.
- Checkpoint 1-4 của các thành viên khác nhau đồng thời về seed, ngân sách và shaping.
- Kết quả 20 hoặc 100 lượt trên một seed đánh giá chưa mô tả đầy đủ độ bền của chính sách.
- Reward theo tọa độ có thể khuyến khích đường đi ngoài ý muốn ở một số màn.

### Thành viên

| Thành viên | Mã sinh viên |
|---|---:|
| Nguyễn Thị Hiền | 24022321 |
| Vũ Hoàng Diệu Linh | 24022387 |
| Nguyễn Thị Thu Cúc | 24022273 |
| Lê Hồng Phương Chi | 24022270 |

<div align="center">
  <p>Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội</p>
</div>
# Bộ nộp cuối kỳ - Nhóm 10

Bộ nộp này được dựng từ commit mã nguồn
`c35ad812b40cb036e0148bbed2b9e727301583dd` trên nhánh `main`.
`bao-cao.pdf` và `trinh-chieu.pdf` là hai bản cuối đang lưu trên máy
tại thời điểm đóng gói.

## Tệp chấm chính

- `checkpoints/1-1.pt`: checkpoint bắt buộc màn 1-1.
- `checkpoints/1-4.pt`: checkpoint màn thưởng hợp lệ 1-4.
- `checkpoints/2-4.pt`: checkpoint màn ngoài danh sách để xét điểm cộng.
- `danh-gia/`: JSON và video đánh giá 20 lượt, seed 2026.
- `runs/<level>/`: cấu hình chuẩn hóa đường dẫn, `progress.csv` và
  `evals.csv` của lần chạy tạo checkpoint nộp.
- `model_manifest.json`: nguồn và SHA-256 của các checkpoint.
- Các tệp `config.original.yaml` giữ nguyên cấu hình lịch sử trong commit;
  `config.yaml` dùng đường dẫn tương đối, nhất quán trong gói nộp.

## Tái tạo các lần chạy nộp

Cài môi trường trước:

```bash
python -m venv .venv
python -m pip install -e .
```

Màn 1-1 được chạy hai đoạn: 1M bước từ đầu rồi tiếp tục đến 3M bước.

```bash
python -m mario_ppo.train --config configs/submission/1-1-part1.yaml
python -m mario_ppo.train --config configs/submission/1-1-part2.yaml
```

Màn 1-4 dùng checkpoint nguồn 1-1 đã đặt lại bước và optimizer, được
đóng gói tại `checkpoints/sources/1-1-transfer-source.pt`:

```bash
python -m mario_ppo.train --config configs/submission/1-4.yaml
```

Màn 2-4 gồm ba đoạn. Chạy phần 2 đến khi đã lưu checkpoint
`step_001503232.pt`, dừng tiến trình, rồi chạy phần 3:

```bash
python -m mario_ppo.train --config configs/submission/2-4-part1.yaml
python -m mario_ppo.train --config configs/submission/2-4-part2.yaml
python -m mario_ppo.train --config configs/submission/2-4-part3.yaml
```

Các đường dẫn `resume` của phần sau trỏ tới đầu ra do phần trước sinh ra.
Lịch sử gốc và hash checkpoint nguồn nằm trong `source_segments/`.

## Chạy lại giao thức chấm

```bash
python -m mario_ppo.evaluate --ckpt checkpoints/1-1.pt --level 1-1 --episodes 20 --seed 2026 --out danh-gia/ket-qua-1-1.json --video danh-gia/1-1.mp4
python -m mario_ppo.evaluate --ckpt checkpoints/1-4.pt --level 1-4 --episodes 20 --seed 2026 --out danh-gia/ket-qua-1-4.json --video danh-gia/1-4.mp4
python -m mario_ppo.evaluate --ckpt checkpoints/2-4.pt --level 2-4 --episodes 20 --seed 2026 --out danh-gia/ket-qua-2-4.json --video danh-gia/2-4.mp4
```

---

