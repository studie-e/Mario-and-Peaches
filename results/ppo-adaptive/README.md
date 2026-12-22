# Hiền · Bàn giao dữ liệu thí nghiệm 4-2

## Bản V2 ngày 22/12

- **Thử nghiệm PPO thích nghi của Chi:** [giao thức chính thức đã khóa](chi-verify-20261222/official-protocol.json), chưa chạy. Mốc chung là trọng số 1-4 đã ghim SHA-256, `global_step=0` và Adam mới. β-xáo dùng một hoán vị trên toàn rollout rồi giữ β theo mẫu qua các minibatch/epoch; không dùng bản nháp một seed trong [kế hoạch dry-run cũ](chi-verify-20261222/adaptive-trial.json) làm giao thức chính thức.
- [Kiểm predictor với ảnh thật](chi-verify-20261222/real-image-input-verify.json) chỉ xác nhận đường `uint8 obs → encoder đóng băng → predictor V2 → PPO update`; sáu ảnh probe không phải trạng thái Wave 1, và đây không phải kết quả huấn luyện.

- [Gói dữ liệu cho Linh và Cúc](hien-v2/wave1/README.md) có 116 trạng thái train, 22 validation và 55 test. Chỉ dùng nhãn train và validation. Gói test riêng do Cúc giữ không đưa lên Git.
- [Đối chứng 3,77 điểm trên seed 22](REPORT.md) có đủ bốn lượt. Xem [chỉ số tính lại ở độ chính xác kép](reward61/audit.json). Phép chạy seed 11 dừng do chưa khớp trọng số.
- Từ gốc repo, chạy `python -m scripts.hien_wave1 --zip hien-linh-wave1-v2.zip` để đóng gói bộ dự đoán. Bộ demo và pilot dưới đây chỉ dùng kiểm tra mã.

Đọc [báo cáo tự cập nhật](REPORT.md) để xem số nhánh đã lưu và số bộ bảy hành động đã hoàn tất. Chỉ dùng số bộ đầy đủ khi so sánh. Mở `ban-giao.zip` khi có để gửi bản chụp tại thời điểm đóng gói. Kiểm tra trạng thái trước khi kết luận các việc còn lại đã xong.

## Giao dữ liệu

[Giao thức của Cúc](cuc/protocol.json) và [bảng chỉ số ba ca minh họa](cuc/metrics.csv) được lưu riêng để tránh ghi đè khi Hiền chạy lại. Ghép bảng này với [trạng thái demo](hien-v2/demo/states.csv) theo `state_id`. Ba ca có đủ 105 nhánh, mỗi ca 5 bộ seed. Giao thức yêu cầu ít nhất 10 bộ để xếp hạng. Các ô `R_split` trống vì chưa có tập seed ước lượng độc lập.

Giữ riêng `hien-v2/pilot/` để thử quy trình. B22 là checkpoint giữ riêng trong pilot. Giao thức của Cúc dành B33 cho lần chấm cuối. Validation V2 dùng 12 lượt gốc với seed 60000–60011 và mốc x theo bảng 100 lượt. Lưu 4201–4205 riêng trong `validation/branches_original.csv`, tính nhãn từ đủ 4201–4210. Không đổi nhãn pilot thành validation hoặc test.

- **Cúc** dùng `hien-v2/demo/branches.csv` và `states.csv` để kiểm tra xác suất. Ba ví dụ đã được chọn sau khi xem kết quả. Không dùng làm mẫu chấm predictor.
- **Linh** ghép `features.npz` và `states.csv` bằng `state_id`. Ma trận `features` có 512 cột, cùng một encoder 1-4 đã đóng băng cho tất cả. Bảy xác suất, entropy và critic thuộc mạng 4-2 đang điều khiển tại thời điểm đó. Không dùng tọa độ cuối làm đầu vào.
- **Chi** kiểm tra nhóm nhánh đã chấm đủ cùng seed, số mẫu hợp lệ và cách ghép với mạng. Giữ ngoài rollout PPO gốc các hành động đã can thiệp.
- **Hiền** kiểm chi phí `env_steps` bao gồm cả NOOP, phát lại và đối chứng, không chỉ bước sau khi đổi nút. Kiểm thêm số bộ đủ trong `metrics.csv`. Đối chiếu kiểm tra tự động với giao thức trong `protocol.json`.

**Thử nghiệm mở rộng.** `hien-v2/pilot/` dùng B11, C11, C33 và B22 giữ riêng. Mỗi bản chạy ba seed 6201–6203, chụp lần đầu tới x ≥ 1.900 và 2.400 trước khi chọn hành động tiếp. Nếu đã tới cả hai mốc, dừng ghi tiền tố tại mốc thứ hai. Một lượt chết sớm có thể thiếu một hoặc cả hai mốc. Xem `controls.csv` để biết mốc dừng của lượt lấy mẫu, không dùng cờ ở bảng đó để tính tỷ lệ thắng. Tối đa 24 trạng thái × 35 nhánh = 840. Không chọn lượt thay thế theo điểm. Seed tiếp diễn 4101–4105 giống demo nên vẫn là khảo sát.

**Đọc R thận trọng.** max q được chọn và tính trên cùng năm lần lặp. R có thể quá lạc quan. Khi xác nhận trên dữ liệu mới, tách lần chọn nút và lần đo hiệu quả. Không kết luận D bằng 0 nghĩa là trạng thái không quan trọng chỉ từ năm lần thử.

## Các thử nghiệm độc lập

- `reward39/` bắt đầu lại từ `results/ppo-team-20261220/start.pt` trên máy train. Mỗi bản học đến bước 163.840, vẫn dùng lịch giảm lr 1M. Thứ tự B, B lặp, giảm một nửa và chặn hoàn toàn phần thưởng kỷ lục vượt x = 3.161 chỉ trong bước 155.649–159.744. Mọi bản trở về luật B trong đợt 40. So sánh quan sát, hành động, KL, trọng số, gradient sau cắt chuẩn. Không kết luận về điểm ở 1M từ kiểm tra này. Không có bản sao đầy đủ giả lập. Tái hiện từ đầu, kiểm tra log và tensor rồi mới so sánh.
- `entropy/` là thử vận hành UCB, β cố định, ngẫu nhiên và PBT bốn thành viên. Nguồn C11 ở 503.808 bước chỉ lưu cục bộ. Mỗi nhánh 4 đoạn × 128 bước, mỗi vòng validation một lượt seed 8101 tối đa 512 bước. Mọi nhánh reset giả lập và chuẩn hóa khi chuyển đoạn, giữ trọng số và Adam. Đây là phép thử đường chạy. Nếu mọi thành viên bằng điểm, PBT giữ nguyên. Chưa so sánh được chất lượng hay hiệu quả chi phí.

## Tái hiện trong Ubuntu

Từ gốc repo có sẵn môi trường Python của nhóm và trọng số gốc. Không sửa mã nguồn khi tiếp tục bộ phân nhánh. Giữ tên thư mục và thông số để nhận lại kết quả đã ghi. Mỗi nhánh thành công lưu độc lập dưới `parts/` trên máy thu dữ liệu. Hai lệnh kiểm tra dùng sau khi từng bộ đã hoàn tất.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python -m scripts.branch_42 --root results/ppo-adaptive/hien-v2 --mode both --workers 7
python -m scripts.check_hien_branches results/ppo-adaptive/hien-v2/demo
python -m scripts.check_hien_branches results/ppo-adaptive/hien-v2/pilot
python -m pytest -q tests/test_hien_adaptive.py
```

Để chạy lại đối chứng trong thư mục mới, dùng các lệnh sau. Cần có các checkpoint cục bộ nêu trên. Không chạy trùng lúc cùng thư mục với phiên đang hoạt động.

```bash
python -m scripts.reward_fork_42 --root results/ppo-adaptive/reward39-new
python -m scripts.entropy_lab --root results/ppo-adaptive/entropy-new --rounds 4 --steps 128 --episodes 1 --limit 512
```

Lệnh `python -m scripts.hien_summary` cập nhật báo cáo ngay cho các thư mục chuẩn `hien-v2`, `reward39`, `entropy`. Thêm `--hours 12` để đọc tệp mỗi phút, tối đa 12 giờ. Không cần mạng sau khi bắt đầu. Cần giữ máy thức và WSL chạy. Nếu tiến trình dừng, xem log trong `tmp/pdfs/hien42-02.*`, `hien-reward39-01.*`, `hien-control-01.*` và `hien-report-01.*` trước khi xử lý.
