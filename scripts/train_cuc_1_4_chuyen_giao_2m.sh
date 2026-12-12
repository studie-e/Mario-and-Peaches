#!/bin/bash
# Lần chạy chuyển giao 1-4, ngân sách 2M, để so cùng ngân sách với runs/1-4/cuc-tu-dau-g099-seed1-2m.
# Cấu hình giống hệt lần từ đầu (lấy chính config.yaml của nó), chỉ đổi resume và run_dir.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/venvs/mario-ppo/bin/python}"
"$PY" -m mario_ppo.train --config runs/1-4/cuc-tu-dau-g099-seed1-2m/config.yaml \
    resume=best_models/1-1/xuat-phat-1-1.pt \
    run_dir=runs/1-4/cuc-chuyen-giao-g099-seed1-2m
