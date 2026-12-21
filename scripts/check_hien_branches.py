"""Read-only validation of a completed branch folder, including CNN features and matched seeds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def audit(folder):
    plan = json.loads((folder/"protocol.json").read_text())["protocol"]
    states = read(folder/"states.csv")
    controls = read(folder/"controls.csv")
    rows = read(folder/"branches.csv")
    metrics = read(folder/"metrics.csv")
    seeds = plan["seeds"]
    ids = [s["state_id"] for s in states]
    require(set(r["key"] for r in controls)==set(plan["keys"]), "missing reference")
    require(len(set(ids))==len(ids)==len(metrics)>0, "state or metric count")
    require(len(rows)==len(ids)*7*len(seeds), "not all branches completed")
    if plan["mode"] == "demo":
        expected={"B11-01":(1979,3538,0),"Chi-02":(2000,3567,0),"Chi-21":(422,3161,1)}
        require(set(ids)==set(expected),"missing demo")
        for c in controls:
            require(tuple(int(c[k]) for k in ("steps","end_x","flag"))==expected[c["key"]],"bad control")
    with np.load(folder/"features.npz", allow_pickle=False) as f:
        require(f["state_id"].tolist()==ids, "feature order")
        require(f["features"].shape==(len(ids),512) and np.isfinite(f["features"]).all(), "feature matrix")
    for s in states:
        sid=s["state_id"]
        group=[r for r in rows if r["state_id"]==sid]
        require(all(r["valid"]=="1" and r["obs_hash"]==s["obs_hash"] and r["flag"] in ("0","1")
                    and int(r["prefix_steps"])+1==int(s["step"]) and
                    int(r["prefix_steps"])+int(r["steps_left_used"])<=3000 for r in group),"invalid branch")
        flags={(int(r["continuation_seed"]),int(r["action"])):int(r["flag"]) for r in group}
        require(set(flags)=={(seed,i) for seed in seeds for i in range(7)}, "missing pair")
        m, = [row for row in metrics if row["state_id"]==sid]
        p=np.array([float(s[f"p{i}"]) for i in range(7)])
        require((p>=0).all() and np.isclose(p.sum(),1),"invalid policy")
        q=np.array([[flags[seed,i] for i in range(7)] for seed in seeds]).mean(axis=0)
        require(int(m["sets"])==len(seeds) and np.allclose(q,[float(m[f"q{i}"]) for i in range(7)]),"mean")
        require(np.isclose(np.ptp(q),float(m["D"])) and np.isclose(q.max()-p@q,float(m["R"])),"D or R")
        print(sid, "wins by action",np.rint(q*len(seeds)).astype(int).tolist())
    steps=sum(int(r["prefix_steps"])+int(r["steps_left_used"])+int(r["noops"]) for r in rows)
    steps+=sum(int(c["steps"])+int(c["noops"]) for c in controls)
    status=json.loads((folder/"status.json").read_text())
    require(status["env_steps"]==steps and status["branches"]==status["target"]==len(rows),"wrong cost")
    print(f"Verified {len(rows)} branches, {len(ids)} states, {steps} env steps including references.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    audit(p.parse_args().folder)
