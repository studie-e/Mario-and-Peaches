"""Controlled PPO transfer experiments on 1-2; run from repository root."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/1-2/hien-ablation-20261129'
SOURCE = ROOT / 'best_models/1-1/xuat-phat-1-1.pt'
VARIANTS = [('gamma09', 'algo.gamma=0.9'),
            ('lr1e4', 'algo.lr=0.0001'),
            ('entropy003', 'algo.ent_coef=0.03')]


def run(command, log):
    with log.open('w', encoding='utf-8') as stream:
        subprocess.run(command, cwd=ROOT, env=os.environ.copy(),
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    status = OUT / 'status.json'
    manifest = {'source': str(SOURCE),
                'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                'variants': VARIANTS, 'budget_per_run': 1000000,
                'primary_comparison': 'Final checkpoint, 20 episodes seed 2026; secondary seed 2027.',
                'hypotheses': {
                    'gamma09': 'Isolate gamma effect using the same Cuc source; old runs confounded source and gamma.',
                    'lr1e4': 'Smaller updates may preserve transferred skills, but may adapt too slowly.',
                    'entropy003': 'Stronger exploration may escape unsuccessful behavior, but may reduce precision.'},
                'algorithm': 'Keep required PPO. No evaluator or model input changes.',
                'limitations': 'One training seed is exploratory, not a robust superiority claim. Existing baseline is reused; environment differences are recorded.'}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    rows = []
    try:
        import torch
        ck = torch.load(SOURCE, map_location='cpu', weights_only=False)
        assert ck['global_step'] == 0 and not ck['optimizer']['state']
        for name, override in VARIANTS:
            folder = OUT / name
            folder.mkdir()
            status.write_text(json.dumps({'state': 'TRAINING', 'variant': name}))
            command = [sys.executable, '-m', 'mario_ppo.train', 'level=1-2',
                       'device=cpu', 'seed=1', 'algo.gamma=0.99', 'algo.lr=0.00025',
                       'algo.ent_coef=0.01', 'algo.num_envs=16', 'algo.num_steps=256',
                       'torch_threads=2', 'algo.total_steps=1000000',
                       'checkpoint_every=500000', 'eval_episodes=5', 'video=true',
                       f'resume={SOURCE}', f'run_dir={folder}', override]
            (folder / 'command.json').write_text(json.dumps(command, indent=2))
            run(command, folder / 'train.log')
            checkpoints = sorted((folder / 'checkpoints').glob('step_*.pt'))
            assert checkpoints
            status.write_text(json.dumps({'state': 'EVALUATING', 'variant': name}))
            for checkpoint in checkpoints:
                for seed in (2026, 2027):
                    output = folder / f'{checkpoint.stem}-seed{seed}.json'
                    run([sys.executable, '-m', 'mario_ppo.evaluate', '--ckpt', str(checkpoint),
                         '--level', '1-2', '--episodes', '20', '--seed', str(seed),
                         '--out', str(output)], output.with_suffix('.log'))
                    result = json.loads(output.read_text())
                    rows.append({'variant': name, 'final_checkpoint': checkpoint == checkpoints[-1],
                                 'result': result})
                    (OUT / 'summary.json').write_text(json.dumps(rows, indent=2))
        baseline = ROOT / 'baseline/step_001003520.pt'
        status.write_text(json.dumps({'state': 'EVALUATING', 'variant': 'baseline'}))
        for seed in (2026, 2027):
            output = OUT / f'baseline-seed{seed}.json'
            run([sys.executable, '-m', 'mario_ppo.evaluate', '--ckpt', str(baseline),
                 '--level', '1-2', '--episodes', '20', '--seed', str(seed),
                 '--out', str(output)], output.with_suffix('.log'))
            rows.append({'variant': 'baseline', 'final_checkpoint': True,
                         'result': json.loads(output.read_text())})
        (OUT / 'summary.json').write_text(json.dumps(rows, indent=2))
        status.write_text(json.dumps({'state': 'ALL_COMPLETED'}))
    except BaseException as error:
        status.write_text(json.dumps({'state': 'FAILED', 'error': repr(error)}))
        raise


if __name__ == '__main__':
    main()
