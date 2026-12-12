# Kết quả màn thưởng 1-4, màn ngoài danh sách 2-4 và so sánh học chuyển giao với huấn luyện từ đầu

Phần của Cúc, cập nhật ngày 07/12/2026. Thay cho [kết luận ngày 03/12](ket-luan-cuc-1-4-chuyen-giao-vs-tu-dau.md), vì bản đó mới có cặp so sánh ở mức 1M.

## 1. Giao thức đánh giá

Mọi số "thắng/lượt" trong tài liệu này được chấm bằng `mario_ppo/evaluate.py` không sửa đổi, theo đúng lệnh ở Mục 4 của đề:

```bash
python -m mario_ppo.evaluate --ckpt <checkpoint.pt> --level <màn> --episodes 20 --seed 2026 --out <kết-quả.json>
```

- **Môi trường chấm:** `eval_mode=True`, tức là tắt mọi mẹo huấn luyện (định hình phần thưởng, cắt lượt khi không tiến), tắt chuẩn hóa phần thưởng và tắt NOOP ngẫu nhiên lúc train. Lượt thứ *i* bắt đầu sau *nᵢ* ∈ {0, …, 30} bước NOOP, sinh từ seed 2026. Chính sách lấy mẫu ngẫu nhiên như lúc train. Mỗi lượt dài tối đa 3000 bước (giá trị mặc định của `--max-steps`).
- **Ngưỡng đạt:** chạm cờ ít nhất 16/20 lượt.
- **100 lượt:** cùng lệnh, chỉ đổi `--episodes 100`. Nhóm dùng mức này để so sánh, vì với 20 lượt, khoảng tin cậy 95% của một tỉ lệ 17/20 trải từ 0,64 đến 0,95. Khoảng tin cậy trong tài liệu là khoảng Wilson 95%.
- **Không dùng để kết luận:** `evals.csv` (5 lượt mỗi checkpoint) và các cột `x_pos`, `flag_rate` trong `progress.csv` (100 lượt train gần nhất, có mẹo huấn luyện và NOOP ngẫu nhiên). Hai nguồn này chỉ dùng để xem tốc độ học ở Mục 3.3.
- **Tính lặp lại:** chấm lại checkpoint 2M từ đầu (`step_002002944`) trên máy của Cúc cho đúng 98/100 và x trung bình 2264,71, trùng từng số với lần Hiền chấm trên máy khác (`results/so-sanh-1-4-bon-nguoi-100-luot-20261204/cuc.json`).
- **Xác định model:** mỗi checkpoint được ghi bằng đường dẫn, `global_step` và SHA-256. Mốc ngân sách "1M", "2M", "3M" ứng với checkpoint thật ở 1.003.520, 2.002.944 và 3.002.368 bước, vì mỗi lần cập nhật thu đủ 16 × 256 = 4096 bước.

## 2. Màn thưởng 1-4

**Đã đạt: 20/20 theo lệnh Mục 4, 100/100 khi chấm 100 lượt.** Model nộp được **học chuyển giao từ checkpoint 1-1 của nhóm**, có thêm định hình phần thưởng lúc train.

### 2.1 Nguồn của model nộp

| Mục | Giá trị |
|---|---|
| Tệp nộp | `nop-bai/checkpoints/1-4.pt` (cùng tệp với `runs/1-4/chi/checkpoint_3m.pt` và `best_models/1-4/selected-20261204/checkpoint.pt`) |
| SHA-256 | `8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191` |
| Người train, seed | Chi, seed 2 |
| Điểm xuất phát | `best_models/1-1/xuat-phat-1-1.pt` (SHA-256 `4d6a49f3…`), tạo bằng `scripts/chuyen_giao.py` từ checkpoint 1-1 của Cúc (`runs/1-1/cuc/gamma099-seed1-3m`, 3.002.368 bước, 20/20 và 100/100 trên 1-1). Giữ trọng số, đưa `global_step` về 0 và dùng optimizer Adam mới. |
| Ngân sách | `total_steps` = 3M, checkpoint 3.002.368 bước. Dưới mức trần 10M của đề. |
| Cấu hình | `runs/1-4/chi/config.yaml`: γ = 0,99, 16 môi trường × 256 bước, lr 2,5·10⁻⁴ giảm tuyến tính, các khóa còn lại như `configs/default.yaml` |
| Mẹo chỉ dùng khi train | `CastleRewardShaping`: +10 khi chạm rìu/cờ, +0,01 cho mỗi đơn vị vượt mốc x xa nhất, −0,05 mỗi bước không vượt mốc sau 30 bước ân hạn, cắt lượt sau 150 bước không tiến |

### 2.2 Kết quả và các ứng viên khác

| Ứng viên 1-4 | Cách train | Bước | Lệnh Mục 4 (20 lượt) | 100 lượt | KTC 95% (100 lượt) |
|---|---|---:|---:|---:|---|
| **Chi (nộp)** | Chuyển giao từ 1-1 + định hình phần thưởng, seed 2 | 3.002.368 | **20/20** | **100/100** | 0,96–1,00 |
| Linh | Chuyển giao từ 1-1, seed 2 | 9.506.816 | 20/20 | 100/100 | 0,96–1,00 |
| Hiền | Chuyển giao từ 1-1, seed 1, chạy tiếp bản 1M | 5.001.216 | — | 98/100 | 0,93–0,99 |
| Cúc | Từ đầu, seed 1 | 2.002.944 | 20/20 | 98/100 | 0,93–0,99 |

Nhóm chọn Chi vì Chi và Linh cùng thắng 100/100 và Chi dùng ít bước hơn. Kết quả này không chứng minh model của Chi có xác suất thắng cao hơn model của Linh. Nguồn số liệu: `nop-bai/danh-gia/ket-qua-1-4.json` (20 lượt) và `results/so-sanh-1-4-bon-nguoi-100-luot-20261204/` (100 lượt).

## 3. Học chuyển giao so với huấn luyện từ đầu trên 1-4, cùng ngân sách

### 3.1 Thiết kế

Mỗi cặp gồm hai lần chạy dùng **cùng tệp cấu hình, cùng seed train 1 và cùng `total_steps`**. Hai lần chạy trong cặp chỉ khác khóa `resume`:

- **Chuyển giao:** `resume=best_models/1-1/xuat-phat-1-1.pt`, tức trọng số 1-1 của Cúc, bước 0 và optimizer mới.
- **Từ đầu:** `resume: null`, khởi tạo ngẫu nhiên.

Cấu hình chung: γ = 0,99, λ = 0,95, ε = 0,2, 16 môi trường × 256 bước, 8 minibatch, 4 epoch, lr 2,5·10⁻⁴ với `anneal_lr: true`, hệ số entropy 0,01, trọng số phần thưởng (1, 1, 2, 0,05, 0,05), tập hành động `simple`, **không định hình phần thưởng**. Do đó model nộp của Chi không thuộc phép so sánh này.

Ngân sách được giữ bằng nhau theo đúng `total_steps`, không cắt một lần chạy dài ở giữa chừng. Lý do là `anneal_lr` giảm lr theo `total_steps`: checkpoint 1M của một lần chạy 2M vẫn đang học với lr khoảng 0,5·lr₀, nên không tương đương với checkpoint cuối của một lần chạy 1M.

| Ngân sách | Chuyển giao | Từ đầu |
|---|---|---|
| 1M | `runs/1-4/hien-best-cuc-gamma099-seed1-1m-20261126` (Hiền chạy trên máy của Hiền) | `runs/1-4/cuc-tu-dau-g099-seed1-1m` (Cúc) |
| 2M | `runs/1-4/cuc-chuyen-giao-g099-seed1-2m` (Cúc, `scripts/train_cuc_1_4_chuyen_giao_2m.sh`) | `runs/1-4/cuc-tu-dau-g099-seed1-2m` (Cúc) |

Hai lần chạy 2M dùng chính `config.yaml` của lần chạy từ đầu và chạy trên cùng một máy (WSL, CPU, 2 luồng Torch). Lần chuyển giao 2M chạy ở commit `eaa154a`. So với commit `30ce85b`, nơi lưu lần từ đầu (lần đó không ghi `code_commit.txt`), `mario_ppo/` chỉ có thêm wrapper `CastleRewardShaping` của Chi. Wrapper này chỉ bật khi cấu hình có các khóa `shaping_*`, mà cả hai lần chạy đều không có. Lần này từng bị tạm dừng bằng SIGSTOP ở khoảng 1,04M bước rồi chạy tiếp trong cùng tiến trình, nên không có `resume` và lịch lr không bị ảnh hưởng.

### 3.2 Kết quả chấm theo giao thức Mục 1

| Ngân sách | Lần chạy | 20 lượt ở 0,5M | 20 lượt ở 1M | 20 lượt ở 1,5M | 20 lượt ở 2M | **100 lượt, checkpoint cuối** | KTC 95% | x trung bình (100 lượt) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 1M | Chuyển giao | 16/20 | 17/20 | | | **94/100** | 0,88–0,97 | 2254 |
| 1M | Từ đầu | 18/20 | 19/20 | | | **91/100** | 0,84–0,95 | 2235 |
| 2M | Chuyển giao | 20/20 | 17/20 | 20/20 | 20/20 | **97/100** | 0,92–0,99 | 2254 |
| 2M | Từ đầu | 15/20 | 18/20 | 20/20 | 20/20 | **98/100** | 0,93–0,99 | 2265 |

Nguồn JSON:
- Cặp 1M: `best_models/1-4/evaluation_100.json`, `runs/1-4/hien-best-cuc-gamma099-seed1-1m-20261126/evaluations/`, `results/so-sanh-chuyen-giao-tu-dau-1-4/tu-dau_step_001003520_100.json`, `danh-gia-tam/1-4_cuc-tu-dau-g099-seed1-1m_step_*.json`.
- Cặp 2M: `results/so-sanh-chuyen-giao-tu-dau-1-4/{chuyen-giao,tu-dau}-2m_step_*.json`, sinh bằng `scripts/cham_cuc_1_4_so_sanh_2m.sh`.

Ở cả hai ngân sách, hai checkpoint cuối của cặp **không khác nhau có ý nghĩa**. Ở 1M, chuyển giao thắng 94/100 còn từ đầu thắng 91/100 (kiểm định chính xác Fisher hai phía p ≈ 0,59). Ở 2M, chuyển giao thắng 97/100 còn từ đầu thắng 98/100 (p = 1,0). Bên nào cao hơn cũng đổi chiều giữa hai ngân sách, và khoảng tin cậy của hai bên chồng lên nhau gần hết.

Kết quả 20 lượt ở các checkpoint giữa chừng dao động mạnh. Ví dụ, lần chuyển giao 2M thắng 20/20 ở 0,5M, rồi chỉ 17/20 ở 1M, rồi lại 20/20 ở 1,5M. Một bảng 20 lượt duy nhất vì thế không đủ để xếp hạng hai lần chạy.

Trong dữ liệu này, tăng ngân sách tạo khác biệt lớn hơn đổi điểm xuất phát. Từ 1M lên 2M, cả hai cách đều tăng: chuyển giao từ 94 lên 97, từ đầu từ 91 lên 98 trên 100 lượt. Ở cùng một ngân sách, hai cách chênh nhau không quá 3 lượt. Tuy vậy, mỗi mức tăng này cũng mới dựa trên một seed.

### 3.3 Tốc độ học

Bảng dưới ghi bước đầu tiên mà trung bình 100 lượt train gần nhất trong `progress.csv` vượt mỗi mốc. Số liệu tính bằng `scripts/moc_toc_do_hoc.py`.

| Ngân sách | Lần chạy | x ≥ 2000 | flag_rate ≥ 0,5 | flag_rate ≥ 0,8 | flag_rate ≥ 0,95 | Entropy ở lần cập nhật đầu |
|---|---|---:|---:|---:|---:|---:|
| 1M | Chuyển giao | 143k | 299k | 508k | 782k | 0,39 |
| 1M | Từ đầu | 238k | 295k | 528k | 893k | 1,94 |
| 2M | Chuyển giao | 164k | 213k | 410k | 664k | 0,40 |
| 2M | Từ đầu | 213k | 262k | 438k | 922k | 1,94 |

Hình: `figures/so-sanh-chuyen-giao-tu-dau-1-4-2m.png` (cặp 2M) và `figures/so-sanh-chuyen-giao-tu-dau-1-4.png` (cặp 1M), vẽ bằng `scripts/ve_do_thi.py`.

- **Chuyển giao khởi động nhanh hơn ở cả hai cặp.** Lần chuyển giao chạm x ≥ 2000 sớm hơn 95k bước (cặp 1M) và 49k bước (cặp 2M). Ở cặp 2M, nó cũng đạt flag_rate ≥ 0,5 sớm hơn 49k bước và ≥ 0,8 sớm hơn 28k bước. Lý do là trọng số 1-1 đã biết chạy sang phải và nhảy qua chướng ngại.
- **Lợi thế này hẹp lại rất nhanh.** Đến mốc flag_rate ≥ 0,5, chênh lệch ở cặp 1M chỉ còn −4k bước, tức lần từ đầu còn nhanh hơn một chút. Sau khoảng 0,5M bước, đường flag_rate của hai lần chạy gần như trùng nhau. Đoạn khó của 1-4 (mê cung lâu đài, lửa, Bowser) không có trong 1-1, nên cả hai lần chạy đều phải học nó từ đầu.
- **Chẩn đoán PPO cho thấy chính sách 1-1 phải điều chỉnh.** Lần chuyển giao bắt đầu với entropy 0,40, vì chính sách 1-1 đã gần tất định. Lần từ đầu bắt đầu ở 1,94, gần ln 7 ≈ 1,95, tức chính sách gần như đều. Ở lần cập nhật đầu tiên, lần chuyển giao có approx KL 0,145 và clipfrac 0,20, so với 0,007 và 0,07 ở lần từ đầu. Sau đó entropy của lần chuyển giao *tăng* lên khoảng 0,9 rồi mới giảm. Nghĩa là PPO phải "mở" lại chính sách 1-1 để khám phá màn mới.
- Mốc flag_rate ≥ 0,95 ở cặp 2M chênh nhau 258k bước, nghiêng về chuyển giao. Tuy vậy, cột này đo trên lượt train (có NOOP ngẫu nhiên, flag_rate dao động quanh 0,9–1,0 trong một thời gian dài), nên nhạy với nhiễu. Kết quả chấm 100 lượt ở Mục 3.2 không cho thấy khác biệt.

### 3.4 Kết luận

Trên màn 1-4, với cùng cấu hình, cùng seed train và cùng `total_steps`, **học chuyển giao từ checkpoint 1-1 giúp tác tử tiến xa sớm hơn trong khoảng 0,2M bước đầu, nhưng không làm tăng kết quả cuối**: 94 so với 91 lượt thắng ở 1M, 97 so với 98 ở 2M, đều trên 100 lượt chấm theo giao thức Mục 1. Cả bốn lần chạy đều vượt ngưỡng 16/20 khi hết ngân sách. Thêm ngân sách (1M lên 2M) cải thiện kết quả nhiều hơn là đổi điểm xuất phát.

Giới hạn:
- Mỗi ô chỉ có **một seed train**, nên chưa tách được hiệu ứng của điểm xuất phát khỏi độ biến thiên giữa các seed.
- Cặp 1M chạy trên hai máy khác nhau. Cặp 2M chạy cùng máy. Hai cặp cho cùng kết luận.
- Phép so sánh không có định hình phần thưởng. Model nộp của Chi (chuyển giao + định hình phần thưởng, seed 2, 3M) vì thế không có lần chạy từ đầu tương ứng.

## 4. Màn ngoài danh sách 2-4

**Model chọn: 20/20 theo lệnh Mục 4, 98/100 khi chấm 100 lượt.** 2-4 không có trong danh sách màn thưởng (1-2, 1-4, 2-1, 3-1, 3-3, 4-1, 5-2, 6-1), nên nhóm dùng nó cho phần điểm thưởng. Đề chỉ nêu 4-2, 7-1, 8-1 làm ví dụ. Câu hỏi giảng viên có chấp nhận 2-4 hay không vẫn còn mở trong [kế hoạch nhóm](../ke-hoach-mario-ppo.md).

### 4.1 Nguồn của model

| Mục | Giá trị |
|---|---|
| Tệp | `best_models/2-4/checkpoint_3m.pt` (cùng tệp với `runs/2-4/hien-resume-seed1-3m-part2/checkpoints/step_003002368.pt`) |
| SHA-256 | `c9203741edcdea57a68d2d1b07832b8d71ba04e2fe9d49136aa86f775f568dac` |
| Người train, seed | Hiền, seed 1 |
| Điểm xuất phát | `runs/2-4/hien-transfer-seed1-1m/xuat-phat-1-4.pt` (SHA-256 `55aa1670…`), tạo bằng `scripts/chuyen_giao.py` từ **model 1-4 nộp của Chi** (SHA-256 `8bc52f82…`, Mục 2.1). Giữ trọng số, bước 0, optimizer mới. Chuỗi nguồn đầy đủ: 1-1 của Cúc → 1-4 của Chi → 2-4 của Hiền. |
| Cấu hình | `configs/hien_2-4_transfer.yaml` và `configs/hien_2-4_resume3m.yaml`: γ = 0,99, 16 môi trường × 256 bước, lr 2,5·10⁻⁴ giảm tuyến tính, **không định hình phần thưởng** |
| Ngân sách | 3.002.368 bước, tính từ bước 0 của điểm xuất phát |

Model 3M **không phải một lần chạy 3M liền mạch**. Nó được train qua ba đoạn:

1. `runs/2-4/hien-transfer-seed1-1m`: `total_steps` = 1M, từ 0 đến 1.003.520 bước. Đến cuối đoạn này lr giảm về gần 0.
2. `runs/2-4/hien-resume-seed1-3m`: `resume` checkpoint 1.003.520 với `total_steps` = 3M. Lịch lr được tính lại theo tổng mới, nên lr bật từ 1,4·10⁻⁷ lên 1,66·10⁻⁴ rồi giảm dần. Đoạn này bị ngắt ở khoảng 1,58M bước.
3. `runs/2-4/hien-resume-seed1-3m-part2`: `resume` checkpoint 1.503.232 bước, chạy đến 3.002.368. Phần đã train sau 1.503.232 ở đoạn 2 bị bỏ.

Muốn tái tạo model này phải chạy lại đủ ba đoạn theo thứ tự (`scripts/train_hien_2_4_resume3m.sh` và `scripts/resume_hien_2_4_3m.sh`).

### 4.2 Kết quả

| Checkpoint 2-4 | Bước | Lệnh Mục 4 (20 lượt) | 100 lượt | KTC 95% (100 lượt) | x trung bình (100 lượt) |
|---|---:|---:|---:|---|---:|
| Đoạn 1 | 503.808 | 8/20 | — | | |
| Đoạn 1, hết ngân sách 1M | 1.003.520 | 18/20 | 88/100 | 0,80–0,93 | 2163 |
| Đoạn 3 | 2.002.944 | 17/20 | — | | |
| Đoạn 3 | 2.502.656 | 18/20 | — | | |
| **Đoạn 3, model chọn** | **3.002.368** | **20/20** | **98/100** | 0,93–0,99 | 2238 |

Nguồn JSON: `runs/2-4/hien-transfer-seed1-1m/step_*_{20,100}.json`, `runs/2-4/hien-resume-seed1-3m-part2/step_*_{20,100}.json`, `best_models/2-4/evaluation_{20,100}.json`.

Train thêm từ 1M lên 3M nâng kết quả 100 lượt từ 88/100 lên 98/100. Hai khoảng tin cậy chỉ chạm nhau ở 0,93, và kiểm định chính xác Fisher hai phía cho p ≈ 0,01. Vậy đây là cải thiện rõ của lần chạy này, nhưng mới có một seed train. Ở 2M và 2,5M, kết quả 20 lượt chưa tốt hơn bản 1M. Chỉ checkpoint cuối, khi lr đã giảm về gần 0, mới thắng đủ 20/20.

Trên 2-4, nhóm **chưa có lần chạy từ đầu** để so sánh, nên không thể nói chuyển giao từ 1-4 giúp được bao nhiêu trên màn này. Có một chỉ dấu gián tiếp: cùng cấu hình chuyển giao 1M, model 1-4 làm điểm xuất phát cho 18/20 trên 2-4 và 0/20 trên 8-1, còn model 1-1 cho 1/20 trên 4-2 và 4/20 trên 7-1 (xem [phần của Hiền](bao-cao-phan-hien.md)). 2-4 cũng là màn lâu đài giống 1-4. Tuy vậy, mỗi màn chỉ có một nguồn và một seed, nên chưa tách được ảnh hưởng của nguồn khỏi độ khó của từng màn.
