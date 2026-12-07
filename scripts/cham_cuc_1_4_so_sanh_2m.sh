#!/bin/bash
# Chấm theo lệnh Mục 4 (seed 2026, tối đa 3000 bước) cho cặp so sánh cùng ngân sách 2M trên 1-4.
# Dùng: bash scripts/cham_cuc_1_4_so_sanh_2m.sh tu-dau|chuyen-giao
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/venvs/mario-ppo/bin/python}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
case "$1" in
  tu-dau) run=runs/1-4/cuc-tu-dau-g099-seed1-2m ;;
  chuyen-giao) run=runs/1-4/cuc-chuyen-giao-g099-seed1-2m ;;
  *) echo "tham số: tu-dau | chuyen-giao" >&2; exit 2 ;;
esac
out=results/so-sanh-chuyen-giao-tu-dau-1-4
mkdir -p "$out"
for ck in "$run"/checkpoints/step_*.pt; do
  name=$(basename "$ck" .pt)
  f="$out/$1-2m_${name}_20.json"
  [ -f "$f" ] || "$PY" -m mario_ppo.evaluate --ckpt "$ck" --level 1-4 --episodes 20 --seed 2026 --out "$f"
done
last=$(ls "$run"/checkpoints/step_*.pt | sort | tail -1)
"$PY" -m mario_ppo.evaluate --ckpt "$last" --level 1-4 --episodes 100 --seed 2026 \
  --out "$out/$1-2m_$(basename "$last" .pt)_100.json"
