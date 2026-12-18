import hashlib, json, os, subprocess, sys, traceback
from pathlib import Path
ROOT = Path('/mnt/d/hien/Dai hoc/Nam 3/RL/Mario-and-Peaches')
REL = 'runs/1-4/hien-cuc-resume-10m-20261130'
RUN = ROOT / REL
CKPT = ROOT / 'best_models/1-4/checkpoint_1m.pt'
PY = sys.executable
GIT = '/mnt/c/Program Files/Git/cmd/git.exe'
WIN_ROOT = 'D:/hien/Dai hoc/Nam 3/RL/Mario-and-Peaches'

def git(*args):
    return subprocess.check_output([GIT, '-C', WIN_ROOT, *args], text=True).strip()

def main():
    if git('branch', '--show-current') != 'hien':
        raise RuntimeError('Expected hien branch')
    if hashlib.sha256(CKPT.read_bytes()).hexdigest() != '8f68b78ddc7746895c04154c892fb4db8b615d1ed6ad3de3d2f9b22fe43e232c':
        raise RuntimeError('Source checkpoint mismatch')
    RUN.mkdir(parents=True, exist_ok=False)
    command = [PY, '-u', '-m', 'mario_ppo.train', '--config', str(ROOT / 'best_models/1-4/config.yaml'), 'level=1-4', 'device=cpu', 'seed=1', 'torch_threads=2', 'algo.num_envs=16', 'algo.num_steps=256', 'algo.gamma=0.99', 'algo.total_steps=10000000', 'checkpoint_every=500000', 'eval_episodes=5', 'video=true', 'resume='+str(CKPT), 'run_dir='+str(RUN)]
    manifest = dict(source_checkpoint=str(CKPT), start_step=1003520, target_total_steps=10000000, additional_target_steps=8996480, expected_final_step=10002432, source_sha256=hashlib.sha256(CKPT.read_bytes()).hexdigest(), code_commit=git('rev-parse','HEAD'), train_command=command, note='Plan budget includes probe. Resume optimizer and step; linear LR schedule extended from 1M to 10M, not equivalent to uninterrupted 10M training. Original best model preserved.')
    (RUN/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (RUN/'status.txt').write_text('TRAINING\n')
    with (RUN/'train.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    (RUN/'status.txt').write_text('EVALUATING\n')
    final = sorted((RUN/'checkpoints').glob('step_*.pt'))[-1]
    for episodes in (20, 100):
        with (RUN/f'evaluation_{episodes}.log').open('w') as log:
            cmd=[PY,'-m','mario_ppo.evaluate','--ckpt',str(final),'--level','1-4','--episodes',str(episodes),'--seed','2026','--out',str(RUN/f'evaluation_{episodes}.json')]
            if episodes == 20:
                cmd += ['--video', str(RUN/'evaluation_20.mp4')]
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    (RUN/'status.txt').write_text('COMPLETED\n')
    if git('branch','--show-current') != 'hien':
        raise RuntimeError('Results saved on D; branch changed, skipping commit')
    git('add','--',REL)
    git('commit','--only','-m','Save Hien 1-4 continuation to 10M and final evaluations','--',REL)
    print(git('push','origin','hien'), flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        if RUN.exists():
            (RUN/'failure.txt').write_text(traceback.format_exc())
        raise