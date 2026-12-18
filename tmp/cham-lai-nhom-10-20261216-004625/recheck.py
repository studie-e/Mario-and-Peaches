from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, sys
out = Path(__file__).resolve().parent
def check(level):
    import torch
    from mario_ppo import evaluate
    assert Path(evaluate.__file__).resolve().parent == Path("mario_ppo").resolve()
    torch.set_num_threads(1)
    result = evaluate.evaluate_checkpoint(f"checkpoints/{level}.pt", level=level, episodes=20, seed=2026, max_steps=3000, out=out/f"{level}.json")
    saved=json.loads(Path(f"danh-gia/ket-qua-{level}.json").read_text(encoding="utf-8-sig"))
    fields=["global_step","episodes","seed","flag_rate","x_pos","steps","noop_steps"]
    return level,round(20*result["flag_rate"]),result["solved"],[k for k in fields if result[k]!=saved[k]]
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        for f in [pool.submit(check,lv) for lv in ("1-1","1-4","2-4")]:
            print(f.result(),flush=True)
