"""Audit the four Kaggle arms without re-training or publishing weights."""
import argparse
import json
import shutil
from pathlib import Path

import torch


def audit(source, out):
    def read(path):
        return json.loads((source/path).read_text())
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    status = read("status.json")
    require(status == dict(stage="complete", stop=62, seed=22, target=61), "Sai lần chạy")
    ref = read("B/verified.json")["records"]
    raw = read("comparison.json")
    report = {}
    g0 = torch.load(source/"B/gradient.pt", map_location="cpu", weights_only=True).double()
    for tag, fraction in (("B",0.), ("B-repeat",0.), ("half",.5), ("cap",1.)):
        arm = read(tag+"/verified.json")
        records = arm["records"]
        require(len(records) == 62 and records[:60] == ref[:60], "Lịch sử khác nhau")
        require(all(records[60][k] == ref[60][k] for k in ("obs","actions")), "Khác đầu vào")
        require(arm["fraction"] == fraction and abs(arm["withheld"]-3.77*fraction) < 1e-6,
                "Sai lượng thưởng giảm")
        require(all(raw[tag][k] == arm[k] for k in ("target","seed","withheld","raw","kl")), "Sai tổng hợp")
        grad = torch.load(source/tag/"gradient.pt", map_location="cpu", weights_only=True).double()
        if not fraction:
            require(records == ref and torch.equal(grad, g0), "Đối chứng không tái lập")
        row = {k:v for k,v in arm.items() if k != "records"}
        cosine = float(torch.nn.functional.cosine_similarity(g0, grad, dim=0))
        require(abs(cosine) <= 1+1e-10, "Cosine không hợp lệ")
        row.update(gradient_delta_l2=float((grad-g0).norm()), gradient_cosine=min(1.,max(-1.,cosine)))
        for key in ("advantages", "model", "actions"):
            row["first_change_"+key] = next((v["rollout"] for u,v in zip(ref, records)
                                             if u.get(key) != v.get(key)), None)
        report[tag]=row
    out.mkdir(exist_ok=True,parents=True)
    for file in ("status.json","kaggle-run.json","comparison.json"):
        shutil.copyfile(source/file, out/file)
    for tag in report:
        (out/tag).mkdir(exist_ok=True)
        shutil.copyfile(source/tag/"verified.json",out/tag/"verified.json")
    (out/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("--out",type=Path,default=Path("results/ppo-adaptive/reward61"))
    args=parser.parse_args()
    audit(args.source,args.out)
