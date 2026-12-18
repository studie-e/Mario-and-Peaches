#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
level=${1:-4-2}
case "$level" in 4-2|7-1|8-1|2-4) ;; *) echo "Unsupported level: $level" >&2; exit 2 ;; esac
run="runs/$level/hien-transfer-seed1-1m"
python_bin=${MARIO_PYTHON:-python}
mkdir -p "runs/$level"
mkdir "$run"
exec > >(tee -a "$run/job.log") 2>&1
trap 'echo FAILED > "$run/status.txt"' ERR
printf 'TRAINING\n' > "$run/status.txt"
git rev-parse HEAD > "$run/code_commit.txt"
if [[ "$level" == 8-1 || "$level" == 2-4 ]]; then
    source_checkpoint=best_models/1-4/selected-20261204/checkpoint.pt
    printf '%s  %s\n' 8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191 "$source_checkpoint" | sha256sum -c -
    "$python_bin" -m scripts.chuyen_giao "$source_checkpoint" "$run/xuat-phat-1-4.pt"
    sha256sum "$source_checkpoint" "$run/xuat-phat-1-4.pt" > "$run/source_checkpoint.sha256"
else
    sha256sum best_models/1-1/xuat-phat-1-1.pt > "$run/source_checkpoint.sha256"
fi
"$python_bin" -u -m mario_ppo.train --config "configs/hien_${level}_transfer.yaml"
printf 'EVALUATING\n' > "$run/status.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for ck in "$run"/checkpoints/step_*.pt; do
    name=$(basename "$ck" .pt)
    "$python_bin" -m mario_ppo.evaluate --ckpt "$ck" --level "$level" --episodes 20 --seed 2026 --out "$run/${name}_20.json" --video "$run/videos/${name}_20.mp4"
done
printf 'COMPLETED\n' > "$run/status.txt"
