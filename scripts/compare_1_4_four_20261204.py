"""Compare the four selected 1-4 checkpoints with the unchanged official evaluator."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CANDIDATES = {
    'hien': 'runs/1-4/hien-cuc-selected-5m-20261130/checkpoints/step_005001216.pt',
    'linh': 'runs/1-4/linh/transfer-seed2-step009506816/checkpoints/step_009506816.pt',
    'cuc': 'runs/1-4/cuc-tu-dau-g099-seed1-2m/checkpoints/step_002002944.pt',
    'chi': 'runs/1-4/chi/checkpoint_3m.pt',
}

def evaluate(args):
    root, output, owner, relative = args
    import torch
    from mario_ppo.evaluate import evaluate_checkpoint
    torch.set_num_threads(1)
    checkpoint = Path(root)/relative
    start=time.time()
    result=evaluate_checkpoint(checkpoint, level='1-4', episodes=100, seed=2026,
                               max_steps=3000, out=Path(output)/f'{owner}.json')
    return dict(owner=owner, checkpoint=relative,
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                seconds=round(time.time()-start,2), result=result)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--code-commit',required=True)
    args=parser.parse_args()
    output=Path(args.out)
    output.mkdir(parents=True,exist_ok=True)
    if any((output/f"{owner}.json").exists() for owner in CANDIDATES):
        raise RuntimeError("Evaluation output already exists")
    manifest=dict(level='1-4',episodes=100,seed=2026,max_steps=3000,
                  torch_threads_per_worker=1,candidates=CANDIDATES,code_commit=args.code_commit,
                  selection_rule='Highest flag_rate; ties reported as ties, representative chosen by fewer training steps.',
                  caveat='Different training budgets, seeds and methods: checkpoint selection, not a controlled algorithm comparison.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with (output/'dependencies.txt').open('w') as f:
        f.write('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in distributions())))
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(evaluate,(args.root,str(output),owner,path)) for owner,path in CANDIDATES.items()]
        for future in as_completed(futures):
            row=future.result()
            rows.append(row)
            print(f"DONE {row['owner']}: flag={row['result']['flag_rate']}, x={row['result']['mean_x_pos']}, seconds={row['seconds']}",flush=True)
            (output/'partial_summary.json').write_text(json.dumps(rows,indent=2))
    assert all(row['result']['noop_steps']==rows[0]['result']['noop_steps'] for row in rows)
    rows.sort(key=lambda row:(-row['result']['flag_rate'],row['result']['global_step'],row['owner']))
    selection=dict(ranking=rows,top_owners=[row['owner'] for row in rows if row['result']['flag_rate']==rows[0]['result']['flag_rate']],selected_owner=rows[0]['owner'],selection_rule=manifest['selection_rule'],caveat=manifest['caveat'])
    (output/'selection.json').write_text(json.dumps(selection,indent=2))
    print('SELECTED '+selection['selected_owner']+'; tied leaders: '+str(selection['top_owners']),flush=True)

if __name__=='__main__':
    main()