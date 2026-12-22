import csv,hashlib,json,shutil,subprocess,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import torch
from mario_ppo.evaluate import evaluate_checkpoint

SOURCES={'1-1':('best_models/1-1/checkpoint_3m.pt','runs/1-1/cuc/gamma099-seed1-3m'),'1-4':('best_models/1-4/selected-20261204/checkpoint.pt','runs/1-4/chi'),'2-4':('best_models/2-4/checkpoint_3m.pt','runs/2-4/hien-resume-seed1-3m-part2')}
def evaluate(level):
    torch.set_num_threads(1)
    return evaluate_checkpoint(f'nop-bai/checkpoints/{level}.pt',level=level,episodes=20,seed=2026,out=f'nop-bai/danh-gia/ket-qua-{level}.json',video=f'nop-bai/danh-gia/{level}.mp4')
def main():
    checkpoint_dir=Path('nop-bai/checkpoints'); checkpoint_dir.mkdir(exist_ok=True)
    manifest={}
    for level,(source,run) in SOURCES.items():
        target=checkpoint_dir/f'{level}.pt'; shutil.copy2(source,target)
        assert hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(Path(source).read_bytes()).digest()
        manifest[level] = dict(source_in_repo=source, run_in_repo=run,
                               sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                               path=f"checkpoints/{level}.pt", run=f"runs/{level}")
        if level != "2-4":
            folder = Path("nop-bai/runs") / level
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("config.yaml", "progress.csv", "evals.csv"):
                shutil.copy2(Path("runs") / level / name, folder / name)
    out=Path('nop-bai/runs/2-4');out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(SOURCES['2-4'][1]+'/config.yaml',out/'config.yaml')
    segments=[('runs/2-4/hien-transfer-seed1-1m',1003520),('runs/2-4/hien-resume-seed1-3m',1503232),('runs/2-4/hien-resume-seed1-3m-part2',3002368)]
    for name in ['progress.csv','evals.csv']:
        records={}
        for run,stop in segments:
            with open(Path(run)/name) as stream:
                reader=csv.DictReader(stream);fields=reader.fieldnames
                for row in reader:
                    step=int(row['global_step'])
                    if step<=stop: records[step]=row
        with open(out/name,'w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(records[k] for k in sorted(records))
    history=out/'source_segments';history.mkdir(exist_ok=True)
    for i,(run,stop) in enumerate(segments,1):
        for name in ['config.yaml','code_commit.txt','source_checkpoint.sha256']:
            p=Path(run)/name
            if p.exists():shutil.copy2(p,history/f'part{i}_{name}')
    (out/'resume_history.json').write_text(json.dumps(dict(segments=segments,rule='Keep first run to 1003520, interrupted run only through saved checkpoint 1503232, then part2 to 3002368; last-write record per step.',note='Final config uses a 3M schedule extended from original 1M schedule. Environment and RNG reset at resume. Intermediate checkpoint files were removed at user request.'),indent=2))
    shutil.copytree(out, Path("runs/2-4"), dirs_exist_ok=True)
    (Path('nop-bai')/'model_manifest.json').write_text(json.dumps(manifest,indent=2))
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(evaluate,lv):lv for lv in SOURCES}
        for future in as_completed(futures):
            result = future.result()
            level = futures[future]
            result["checkpoint"] = manifest[level]["path"]
            Path(f"nop-bai/danh-gia/ket-qua-{level}.json").write_text(
                json.dumps(result, indent=1), encoding="utf-8")
            print(f"{futures[future]}: {result['flag_rate']}",flush=True)
    (Path('nop-bai')/'code_commit.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],text=True))
if __name__=='__main__':main()