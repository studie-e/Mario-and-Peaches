# Linh bàn giao dự đoán holdout2 cho Cúc

**Cần Cúc khóa trước khi mở nhãn.** Chạy `lock-predictions` theo [PROTOCOL.md](../../../../ppo-validation/holdout2/PROTOCOL.md) với [`predictions.csv`](predictions.csv), [`manifest.json`](manifest.json) và bản `states.csv` đã export. Linh không chạy bước khóa/chấm và không đọc `branches.csv` hay nhãn holdout2.

Nguồn là `D:\Zalo Data\holdout2-export-Linh.zip`, SHA-256 `3d50b90c79c7b8fc8e54154b9f2d2ec01846a34c490ef0d3f39cad90c005098e`. Manifest trong ZIP xác nhận encoder `8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191`, 92 trạng thái từ 8 checkpoint, `states.csv` SHA-256 `bc8ec36effad75c012a2f27961559ffc3c1c4e99c0423d670a36161445da6845`, `features.npz` SHA-256 `877732fd0cd0f0d864a3541fc24e4e8bed565748281c7645740f3e08d7aae0ca`. ZIP chỉ có states, features và manifest; không có nhãn.

| Mô hình | Trạng thái train | SHA-256 mô hình |
|---|---:|---|
| `mlp_cu` | 116 | `5d264d1845b7cbcc04616e6e61e4b6476227ae0cbb4bffe74a476b2efbea527e` |
| `mlp_cu_moi` | 226 | `74e69a6cddd703258ff9688ead9dc95e30302a409459e2bf32c26a76654e4567` |

`predictions.csv` có 184 dòng, đúng 92 ID cho mỗi mô hình, `split=holdout2`, điểm hữu hạn trong [0,1]. Đã chạy `read_predictions` và `check_manifest` của Cúc: hợp lệ. SHA-256 `predictions.csv` = `949a6424c1e22214a1eb9b3ec5f70e4018caf87def22a8beab10a223a5a27684`; SHA-256 `manifest.json` = `09e49446a4bfbe72d9788c6b972b7b23476530508b77bf6f720041d5d36a120a`.

Sau khi Cúc commit `predictions_lock.json`, Cúc mới chạy chấm PR-AUC chính thức trên nhãn D và D_cv. Chưa có điểm holdout2 tại thời điểm bàn giao.
