# Kiểm chứng PPO trên 4-2

Thiết kế đối chứng, thống kê, tìm siêu tham số và chấm độc lập (phần của Cúc). Chạy từ gốc repo, trong Linux/WSL.

| Tệp | Chức năng |
|---|---|
| `experiment_protocol.py` | Seed, chia tập, ngưỡng, ngân sách. Ghi `protocol.json` một lần, không ghi đè |
| `train_test_sampling.py` | Đọc bảng 100 lượt của nhóm, khóa cách dùng theo mục 6.1 của kế hoạch. Ghi `protocol_supplement.json` |
| `check_splits.py` | Ghép dữ liệu nhiều người, đối chiếu bảng 100 lượt, bỏ ảnh trùng giữa các tập, đếm nhãn từng tập |
| `seven_action_branches.py` | Phát lại tới trạng thái cần xét, ép đủ bảy hành động, để mạng chơi tới hết |
| `decision_metrics.py` | Loại dữ liệu hỏng, tính q, H, D, D_cv, R và khoảng bất định |
| `plot_action_results.py` | Hình xác suất chọn nút cạnh tỷ lệ lấy cờ |
| `bayesian_search.py` | Bayesian Optimization, random search, chấm cuối |
| `evaluate_predictions.py` | Chấm mô hình dự đoán của Linh so với hằng, entropy cao, entropy thấp |
| `evaluate_checkpoints.py` | Chấm checkpoint của cả nhóm trên seed giữ riêng, so theo cặp seed train. `--chi-output` chấm vòng 3 của Chi |
| `holdout2.py` | Tập giữ riêng 2: khóa lượt, thu mù, export cho Linh, khóa dự đoán, chấm `mlp_cu` với `mlp_cu_moi` đúng một lần. Giao thức ở `results/ppo-validation/holdout2/PROTOCOL.md` |
| `build_kaggle_notebook.py` | Sinh `notebooks/ppo_validation/*.ipynb` từ mã trên |

## Chạy trên Kaggle CPU

Các notebook cùng đợt chạy song song được. Đợt sau cần Add Input output của đợt trước.

| Đợt | Notebook | Ước tính |
|---|---|---:|
| 1 | `wave1_branches_chi21` (không train) | 1 giờ |
| 1 | `wave1_branches_train_part1`, `part2`, `part3` (không train) | 2,5–5 giờ mỗi cái |
| 1 | `wave1_branches_validation` (không train) | 6–8 giờ |
| 1 | `wave1_branches_test_part1`, `part2` (không train) | 3–6 giờ mỗi cái |
| 1 | `wave1_initial_points_0_1_2`, `wave1_random_search_0_1_2` | 7 giờ mỗi cái |
| 1 | `wave1_initial_points_3_4`, `wave1_random_search_3_4` | 5 giờ mỗi cái |
| 2 | `wave2_bayesian_optimization`, cần 2 notebook `initial_points` | 11 giờ |
| 3a, cùng lúc với đợt 2 | `wave3_baseline_random_seed201`, `202`, `203`, cần 4 notebook train đợt 1 | 7–8 giờ mỗi cái |
| 3b, sau đợt 2 | `wave3_final_evaluation_seed201`, `202`, `203`, cần 4 notebook đợt 1, đợt 2 và 3a cùng seed | 4 giờ mỗi cái |
| 4 | `wave4_report` | vài phút |
| khi Chi xong vòng 3 | `round3_holdout_chi`, cần output Kaggle vòng 3 của Chi | dưới 1 giờ |
| tập giữ riêng 2 | `holdout2_branches_<checkpoint>`, 8 notebook chạy song song (không train) | 1,5–3 giờ mỗi cái |
| tùy chọn | `optional_flag_bonus` | 5 giờ |

Giờ train tính theo 77–93 bước/giây đo ở 14 bản cũ trên Kaggle. Giờ phân nhánh suy từ tốc độ trên laptop.
Bayesian Optimization phải chạy lần lượt nên đợt 2 không rút ngắn được. Baseline có cấu hình cố định, random chỉ
cần init và random, nên đợt 3a chấm hai nhánh này trong lúc đợt 2 chạy. Đợt 3b chỉ còn nhánh bayes.
Hết giờ thì chạy lại chính notebook đó với output cũ làm input, lượt đã xong được bỏ qua. Tải về theo đúng chỗ mã đọc:
`bayesian-search/` của Kaggle vào `results/ppo-validation/bayes/`, `branches/<tập>/` vào `results/ppo-validation/<tập>/`.
Giữ `branches.csv` của test ngoài repo tới khi Linh khóa mô hình.

## Thư mục kết quả `results/ppo-validation/`

| Đường dẫn | Nội dung |
|---|---|
| `REPORT.md`, `PROTOCOL_SUPPLEMENT.md` | Báo cáo và bản bổ sung giao thức |
| `protocol.json`, `protocol_supplement.json` | Giao thức đã khóa. Mã đọc ở đúng chỗ này, không dời |
| `round3_holdout.json` | Cách chấm độc lập vòng 3 của Chi, khóa trước khi có kết quả. `evaluate_checkpoints --chi-output` đọc ở đây |
| `branches.csv`, `states.csv`, `metrics.csv`, `summary.json`, `Chi-21-actions.png` | 105 nhánh của Hiền, ba ca, 5 seed. `audit_ppo_adaptive_data.py` đọc ở đây |
| `chi21_12_seeds.csv` | Chi-21, 12 seed chạy trước trên laptop |
| `chi21/` | Chi-21 đủ 30 seed. `seven_action_branches chi21` ghi vào đây |
| `validation/`, `train_partK/`, `test_partK/` | `seven_action_branches` ghi vào đây. `test_partK/` bị git bỏ qua |
| `bayes/` | Các lượt tìm lr, β, gộp từ nhiều notebook, không có `.pt`. `--root` mặc định của `bayesian_search` |
| `holdout2/` | Giao thức, bảng 48 lượt đã khóa, sau này là bảng chấm công khai. Dữ liệu thu nằm ở `holdout2-PRIVATE/`, git bỏ qua |
| `kaggle-output/` | File zip tải từ Kaggle, còn đủ `.pt`. Git bỏ qua |

## Xử lý kết quả

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.ppo_validation.decision_metrics --data <thư mục có states.csv và branches.csv>
python -m scripts.ppo_validation.plot_action_results --data <thư mục đó> --state Chi-21
python -m scripts.ppo_validation.check_splits --data <các thư mục train và validation> --out <thư mục>
python -m scripts.ppo_validation.evaluate_predictions --predictions predictions.csv --metrics metrics.csv --split validation
python -m scripts.ppo_validation.evaluate_checkpoints --runs runs.csv --out <thư mục> --baseline ppo-goc
python -m pytest -q tests/ppo_validation
```

Tệp của Hiền theo cột ở mục 3.2 của kế hoạch chạy thẳng được. Sửa mã trong thư mục này thì chạy lại
`python -m scripts.ppo_validation.build_kaggle_notebook`.
