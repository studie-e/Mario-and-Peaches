#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
run=runs/2-4/hien-resume-seed1-3m
python_bin=${MARIO_PYTHON:-python}
mkdir "$run"
exec > >(tee -a "$run/job.log") 2>&1
trap 'echo FAILED > "$run/status.txt"' ERR
printf 'TRAINING\n' > "$run/status.txt"
git rev-parse HEAD > "$run/code_commit.txt"
sha256sum runs/2-4/hien-transfer-seed1-1m/checkpoints/step_001003520.pt > "$run/source_checkpoint.sha256"
printf 'Resume from 1003520 steps; target 3000000, actual final 3002368. LR schedule extended from 1M to 3M.\n' > "$run/resume_note.txt"
"$python_bin" -u -m mario_ppo.train --config configs/hien_2-4_resume3m.yaml
printf 'EVALUATING\n' > "$run/status.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for ck in "$run"/checkpoints/step_*.pt; do
    name=$(basename "$ck" .pt)
    "$python_bin" -m mario_ppo.evaluate --ckpt "$ck" --level 2-4 --episodes 20 --seed 2026 --out "$run/${name}_20.json" --video "$run/videos/${name}_20.mp4"
done
"$python_bin" -m mario_ppo.evaluate --ckpt "$run/checkpoints/step_003002368.pt" --level 2-4 --episodes 100 --seed 2026 --out "$run/step_003002368_100.json"
printf 'COMPLETED\n' > "$run/status.txt"
