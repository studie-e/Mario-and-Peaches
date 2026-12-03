#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
run=runs/4-2/hien-transfer-seed1-1m
python_bin=${MARIO_PYTHON:-python}
mkdir -p runs/4-2
mkdir "$run"
exec > >(tee -a "$run/job.log") 2>&1
trap 'echo FAILED > "$run/status.txt"' ERR
printf 'TRAINING\n' > "$run/status.txt"
git rev-parse HEAD > "$run/code_commit.txt"
sha256sum best_models/1-1/xuat-phat-1-1.pt > "$run/source_checkpoint.sha256"
"$python_bin" -u -m mario_ppo.train --config configs/hien_4-2_transfer.yaml
printf 'EVALUATING\n' > "$run/status.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for ck in "$run"/checkpoints/step_*.pt; do
    name=$(basename "$ck" .pt)
    "$python_bin" -m mario_ppo.evaluate --ckpt "$ck" --level 4-2 --episodes 20 --seed 2026 --out "$run/${name}_20.json" --video "$run/videos/${name}_20.mp4"
done
printf 'COMPLETED\n' > "$run/status.txt"
