import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess
import torch
from mario_ppo.evaluate import evaluate_checkpoint

OUT=Path('results/so-sanh-buoi5-20261206')
LEVELS={'2-4','4-2','7-1','8-1'}

def assess(row):
    torch.set_num_threads(1)
    result=evaluate_checkpoint(row['checkpoint'],episodes=20,seed=2026,max_steps=3000,out=OUT/(row['id']+'.json'))
    return dict(row,result=result)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for path in sorted(Path('runs').rglob('*.pt')):
        if 'xuat-phat' in path.name:
            continue
        run=path.parent.parent if path.parent.name=='checkpoints' else path.parent
        ck=torch.load(path,map_location='cpu',weights_only=False)
        if str(ck['config']['level']) not in LEVELS:
            del ck
            continue
        groups[str(run)].append((int(ck['global_step']),path,str(ck['config']['level'])))
        del ck
    inventory=[]
    unique={}
    for run,entries in sorted(groups.items()):
        step,path,level=max(entries,key=lambda x:x[0])
        ck=torch.load(path,map_location='cpu',weights_only=False)
        digest=hashlib.sha256()
        for name,tensor in sorted(ck['model'].items()):
            digest.update(name.encode()); digest.update(tensor.numpy().tobytes())
        key=(level,digest.hexdigest())
        row=dict(id=f'model_{len(inventory):03d}',run=run,checkpoint=str(path),level=level,global_step=step,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),model_sha256=key[1])
        inventory.append(row)
        if key in unique:
            unique[key]['aliases'].append(row)
        else:
            row['aliases']=[]
            unique[key]=row
        del ck
    manifest=dict(episodes=20,seed=2026,max_steps=3000,code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),rule='Final saved checkpoint per run. Identical weights evaluated once. Rank within level by flag_rate; preserve ties.',inventory=inventory)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Starting {len(unique)} unique checkpoints from {len(groups)} runs',flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(assess,row) for row in unique.values()]
        for future in as_completed(futures):
            row=future.result()
            rows.append(row)
            print(f"DONE {len(rows)}/{len(unique)} {row['checkpoint']}: {row['result']['flag_rate']}",flush=True)
            (OUT/'summary.json').write_text(json.dumps(rows,indent=2))
    levels={}
    for level in sorted({row['level'] for row in rows}):
        ranked=sorted([r for r in rows if r['level']==level],key=lambda r:(-r['result']['flag_rate'],-r['result']['mean_x_pos']))
        levels[level]=dict(ranking=ranked,leaders=[r['checkpoint'] for r in ranked if r['result']['flag_rate']==ranked[0]['result']['flag_rate']])
    (OUT/'selection.json').write_text(json.dumps(levels,indent=2))
    for level,data in levels.items():
        print('BEST',level,data['ranking'][0]['result']['flag_rate'],data['leaders'],flush=True)

if __name__=='__main__':
    main()