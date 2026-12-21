"""Short controller experiments. Each segment resets the emulator and reward normalizer.
Never ranks models using the official test seeds. All policies share the same segment budget.
"""
import argparse
import csv
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

ARMS = (0.003, 0.01, 0.03)
BASE = Path("results/ppo-adaptive/entropy")
SOURCE = Path("results/ppo-team-20261220/4-2-C-s11/checkpoints/step_000503808.pt")


@dataclass
class UCB:
    counts: list = field(default_factory=lambda: [0]*len(ARMS))
    gains: list = field(default_factory=lambda: [0.]*len(ARMS))

    def choose(self):
        if 0 in self.counts:
            return self.counts.index(0)
        n = sum(self.counts)
        return max(range(len(ARMS)), key=lambda i:
                   self.gains[i]/self.counts[i]+math.sqrt(2*math.log(n)/self.counts[i]))

    def record(self, i, delta):
        if not -1 <= delta <= 1:
            raise ValueError("Expected validation flag-rate change")
        self.counts[i] += 1
        self.gains[i] += delta


def reproduce(pop, scores, rng):
    """Replace the weakest member only for strictly different scores."""
    if len(scores) != len(pop) or not all(0 <= v <= 1 for v in scores):
        raise ValueError("Bad PBT scores")
    hi, lo = max(scores), min(scores)
    result = list(pop)
    if hi == lo:
        return result
    donor, target = scores.index(hi), scores.index(lo)
    ckpt, beta, _ = pop[donor]
    choices = [v for v in (beta*.8,beta*1.2) if ARMS[0] <= v <= ARMS[-1]]
    result[target] = (ckpt,rng.choice(choices),donor)
    return result


def run(args):
    import torch
    from omegaconf import OmegaConf
    from mario_ppo.evaluate import evaluate_checkpoint
    from mario_ppo.train import train
    from scripts.ppo_suite import digest, save
    root = args.root
    root.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    src = torch.load(args.source, map_location="cpu",weights_only=True)
    if src["config"]["level"] != "4-2":
        raise ValueError("Expected 4-2")
    # Keep the parent's Adam moments and global_step, use a new common finetuning LR schedule.
    initial = src["global_step"]
    plan = dict(source=str(args.source),sha256=digest(args.source),initial=initial,seed=args.seed,
                val_seed=args.validation, episodes=args.episodes, rounds=args.rounds, arms=ARMS,
                steps=args.steps,limit=args.limit, reset_env_each_segment=True,
                schedule="lr=1e-5 constant", kind="controller pilot")
    save(root/"protocol.json",plan)
    rng = random.Random(args.seed)
    bandit = UCB()
    population = [(args.source,b,i) for i,b in enumerate([.003,.01,.02,.03])]
    others = {name:args.source for name in ("fixed", "random", "ucb")}
    total_train = total_eval = 0

    def score(ckpt, out):
        nonlocal total_eval
        res = evaluate_checkpoint(ckpt,level="4-2",seed=args.validation,episodes=args.episodes,
                                  max_steps=args.limit,out=out)
        total_eval += sum(res["steps"])+sum(res["noop_steps"])
        return res["flag_rate"]

    previous = score(args.source,root/"initial.json")
    print("Initial validation", previous,flush=True)
    with (root/"scores.csv").open("w",newline="") as fp:
        writer = None
        for r in range(args.rounds):
            arm = bandit.choose()
            beta = dict(fixed=.01,random=rng.choice(ARMS),ucb=ARMS[arm])
            configs = [(k, v, beta[k], -1) for k,v in others.items()]
            configs += [(f"pbt-{i}",ck,b,parent) for i,(ck,b,parent) in enumerate(population)]
            newpop, scores = [], []
            for key, parent, b, source_index in configs:
                folder = root/f"r{r:02d}-{key}"
                cfg = OmegaConf.create(src["config"])
                cfg.run_dir = str(folder)
                cfg.resume = str(parent)
                cfg.device = "cpu"
                cfg.seed = args.seed+r  # equal stream across treatment and controls
                cfg.torch_threads = 1
                cfg.eval_episodes = 0
                cfg.video = False
                end = initial + (r+1)*args.steps
                cfg.checkpoint_every = end
                cfg.algo.update(dict(ent_coef=b,lr=1e-5,anneal_lr=False,num_envs=1,num_steps=128,
                                     num_minibatches=2,update_epochs=2,total_steps=end))
                save(root/"status.json",dict(stage="train",round=r,method=key))
                train(cfg)
                total_train += args.steps
                ckpt=folder/f"checkpoints/step_{end:09d}.pt"
                val=score(ckpt,folder/"validation.json")
                delta = None
                if key.startswith("pbt"):
                    scores.append(val)
                    newpop.append((ckpt,b,len(newpop)))
                else:
                    others[key] = ckpt
                    if key == "ucb":
                        delta = val-previous
                        bandit.record(arm,delta)
                        previous=val
                row=dict(round=r,method=key,beta=b,parent=str(parent),source_member=source_index,
                         validation=val,delta=delta,ucb_counts=json.dumps(bandit.counts),
                         train_steps=total_train,validation_steps=total_eval,checkpoint=str(ckpt))
                if writer is None:
                    writer=csv.DictWriter(fp,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fp.flush()
                print(key, "round", r, "beta", b, "validation",val,flush=True)
            population = reproduce(newpop,scores,rng)
    save(root/"status.json",dict(stage="complete",total_train=total_train,total_validation=total_eval,
                                  ucb_counts=bandit.counts,ucb_gains=bandit.gains))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--seed",type=int,default=713)
    p.add_argument("--validation",type=int,default=8101)
    p.add_argument("--episodes",type=int,default=1)
    p.add_argument("--limit",type=int,default=512)
    p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--steps",type=int,default=128)
    args = p.parse_args()
    if min(args.steps,args.rounds,args.limit,args.episodes)<1 or args.steps%128:
        p.error("Positive values and a whole number of 128-step rollouts required")
    if args.validation in (2026,123,731):
        p.error("Validation must be separate")
    run(args)
